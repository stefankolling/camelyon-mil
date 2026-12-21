# Range reads: fetching only the bytes extraction reads

Owner decision 2026-12-19, after the failed pilot (spec decision 8, which named this as the fallback). Code:
`src/camelyon_mil/sparse.py` (the fetch) and `src/camelyon_mil/tifflayout.py` (the TIFF layout). Tests:
`tests/test_sparse.py` and `tests/test_tifflayout.py`.

## Why

The router is in the neighbour's flat. The link gives 2–6 MB/s, with drops. The first pilot failed when the
network dropped for several minutes. Whole files would take a long time: CAMELYON16 is 753 GB and CAMELYON17 is
1,461 GB, so CAMELYON16 alone needs 1.5–3 days, and the downloads would saturate the neighbour's line all that
time.

Extraction does not read most of a slide. It reads the tissue at one level, about 0.5 µm/px, and a small,
coarse level for the tissue mask. It never reads level 0, the largest level (about 69 % of tumor_108's bytes),
nor the glass around the tissue.

## What is fetched

For each slide, in this order:

1. **The TIFF metadata.** This is the header, every IFD (its entry count, its entries and the next-IFD
   pointer) and every tag value stored outside its IFD entry: TileOffsets, TileByteCounts, ImageDescription
   (the Philips XML), Software, JPEGTables and so on. tifffile parses the remote file through a seekable stream
   that fetches aligned 1 MiB blocks on demand. The IFD entries are then read raw, so that tags tifffile skips
   are fetched too.
2. **The tissue-mask level and every coarser level, whole.** These pages are small: 0.94 MB for tumor_108.
   The mask reads the whole mask level. OpenSlide hashes the coarsest level into `openslide.quickhash-1`, so
   the sparse copy has the same properties as the whole file.
3. **The extraction-level tiles that the region reads touch.** `extract.plan_slide`, the code
   `extract_slide` itself runs, chooses the level, computes the tissue mask and lays the 112 µm grid on the
   sparse copy. `RegionTiles.level_boxes()` then gives each region's read box, through the same code path as
   `RegionTiles.__getitem__`. Each box selects the JPEG tiles it overlaps, with one pixel of slack on every
   side. The ranges are sorted by offset, merged across gaps of up to 64 KiB and split into runs of at most
   8 MiB. They are then fetched over 8 parallel streams.
4. **The rest of every tile that is only partly there.** The 1 MiB metadata blocks of step 1 cut through tile
   data at their edges. A partly present tile is the one thing that could go wrong silently: OpenSlide decodes
   it without an error, with wrong pixels (`tests/test_tifflayout.py` shows it on a tile cut in half). So every
   tile of every tiled page that the copy holds in part is completed: on tumor_108, 12 tiles (2 on each of
   pages 0–5, 153,593 bytes in 12 requests, measured with the Otsu tissue mask; with CLAM's mask again 12
   tiles, 2 on each of pages 0–5).

The invariant of the finished copy: **every tile of every tiled page is either complete, all its bytes as on
the server, or entirely absent, all zeros.** The tests check it tile by tile against the source, on the
synthetic pyramids, on slides extraction refuses, and on tumor_108.

The Macenko sample reads single grid tiles with `read_tile_direct`. Each of those boxes lies inside its
region's box, so it needs nothing extra.

## The sparse copy

The bytes are not repacked into a new file. The local file has the slide's full logical size, and every
fetched byte is written at its original offset (`pwrite`). Everything else is a hole, which APFS does not
store: tumor_108's copy takes 0.32 GB of disk for 2.15 GB of logical size (0.42 GB with CLAM's tissue mask,
which keeps more tiles). OpenSlide opens the copy like the
original, finds the same IFDs, and decodes exactly the same JPEG tiles. `extract_slide` runs on it unchanged.

The copy is written as `<slide>.tif.part` and renamed to `<slide>.tif` only once complete. A sidecar
`<slide>.tif.fetch.json` records how it was fetched: for a sparse copy the size, ETag, bytes and requests, the
tiles completed per page, and the `region_tiles`, `allow_upsampling` and tissue `mask_method` it was planned
for. The runner passes the first two from each job's extraction options, and `extract_job` refuses a copy planned
for others or with another tissue mask (`FetchPlanMismatch`); the fetcher fetches such a copy again. The runner
deletes the sidecar together with the slide.

### Two corrections to the first design

- **Philips levels are padded.** On disk, a Philips TIFF stores each level padded to whole 512 px tiles.
  OpenSlide clips the padding, so the level's size is level 0's size divided by the downsample. In tumor_108,
  only levels 0 and 1 have exactly their page's size. Level 2 is 31744 × 26880 px, but its page is
  31744 × 27136. Levels are therefore mapped to pages by exact size, and for vendor "philips" also to the one
  page that is larger by less than one tile, with the same tile grid. Anything ambiguous falls back to the
  whole file.
- **Downsamples are not always integers.** OpenSlide gets the level-0 origin `round(lx · ds)` and maps it
  back to `round(lx · ds) / ds`, which can lie up to 0.5 px from `lx`. It then decodes tile columns
  `floor(x / tw)` to `ceil((x + w) / tw) - 1` (OpenSlide 4.0.1, `openslide-grid.c`, `compute_region`). For
  a generic TIFF of odd size, `ds` is not an integer: 1539 / 769 = 2.0016. A box that starts exactly on a tile
  edge then also needs the tile to its left. The integer tile columns alone fail there with "Not a JPEG file",
  as the test of fractional downsamples shows. One pixel of slack per side covers both this case and the
  Macenko boxes. On tumor_108 it adds 1 tile to 3,862.

## What replaces the MD5 check

A whole download is checked end to end against the published MD5. A sparse copy cannot be: the MD5 covers
bytes that are deliberately not fetched. Integrity rests on these checks instead:

- **TLS in transit.** The bucket is HTTPS, and TLS authenticates every record.
- **Every response is the range asked for.** Each range must be answered `206 Partial Content`, with a
  `Content-Range` that starts at the requested offset and gives the size of the HEAD as its total (a server
  without ETags cannot be held by If-Match; a replaced object then shows as another total). A short read is
  retried from the first missing byte, and the range is complete only when exactly the requested length has
  arrived (`fetch._fetch_range`, the same code as the whole downloads).
- **The object cannot change mid-fetch.** The HEAD gives the ETag. Every range request carries
  `If-Match: <ETag>`, and S3 answers 412 if the object has changed. A 412 is not retried: the slide fails
  and its partial copy is deleted.
- **Every tile is complete or absent, and an absent tile cannot be decoded.** Every tile that extraction
  uses is JPEG-decoded by OpenSlide. By the invariant above, a tile is either all there or all zeros, and an
  all-zero tile is not a JPEG stream: OpenSlide raises `Not a JPEG file: starts with 0x00 0x00` rather than
  returning blank pixels. A tile the planning missed therefore fails the slide loudly, at stage "extract"; it
  cannot silently change features. (Without step 4 this would not hold: a tile cut by a metadata block decodes
  silently.) This needs a decoder that refuses zeros. JPEG does, and JPEG 2000 should by the same argument, but
  an uncompressed tile of zeros decodes silently, as black (`tests/test_tifflayout.py`). So every level's page
  must be JPEG or Aperio's JPEG 2000 (`tifflayout.ABSENT_TILE_FAILS`), or the slide falls back to the whole file.

What is lost: nobody checks that the bytes are the *published* file. Each feature file records this. The HDF5
attrs get `fetch = "range"`, `md5_verified = false`, `bytes_fetched`, `fetch_fraction` and the `etag` (none if
the server sent none). The `md5` attr stays: it names the published file the slide came from, and is not a
checksum of what was read. A whole download records `fetch = "whole"` and `md5_verified = true` only when
`download()` checked the MD5. A slide without a readable sidecar claims nothing: `fetch = "unknown"`,
`md5_verified = false`. A check of the MD5s (spec §4.5, check 1) must therefore read `md5_verified`, never `md5`.

**The ETags do not bring the check back.** An object uploaded in one part has S3's MD5 of the object as its
ETag: comparing it with `checksums.md5` would prove that the object read under `If-Match` is the published file.
But all 398 range-fetched slides of the full run record a multipart ETag (`"<hex>-N"`), with N from 39 to 474
parts, always the size divided by 8 MiB and rounded up. Such an ETag is
the MD5 of the parts' MD5s, so only the whole file can reproduce it (`docs/notes/fetch_provenance.py`).

## Equivalence: the proof is in the tests

- **Synthetic pyramid** (`tests/test_sparse.py`): a JPEG-tiled generic TIFF, 3072 × 4096 px at 0.25 µm/px,
  plus one of odd size with non-integer downsamples. Each is served by a local Range server and fetched
  sparsely. The sparse copy has:
  - the same OpenSlide properties as the whole file, quickhash included;
  - an identical mask level image, tissue mask and grid;
  - bit-identical `RegionTiles` items;
  - byte-identical `extract_slide` output (stub encoder, Macenko and HED views and JPEG tiles included),
    in-process and with 2 spawned DataLoader workers.

  Every tile is complete or absent, and partial tiles were completed. Reading a tile that was not fetched
  raises `OpenSlideError`. No byte is fetched twice.
- **tumor_108** (the `data` test, served locally): 333 of 333 regions are bit-identical to the whole file.
  The mask level image is identical, and `estimate_slide_macenko` gives exactly the same stain vectors. Every
  one of the 69,524 tiles on the 9 pages is complete (4,427) or absent (65,097). These counts are from the Otsu
  tissue mask; with CLAM's mask the test passes too (2026-12-22), with 7,849 tiles complete and 61,675 absent.
- **The real bucket** (the `network` test): `remote_layout` of the S3 object equals the local file's layout.
  It fetched 7.8 MB in 8 ranges, and every fetched byte equals the local file's.

## Measured on tumor_108 (2,149,030,366 B, Philips, 9 levels of 512 px JPEG tiles)

The table below was measured with the Otsu tissue mask. With CLAM's mask (Task 16, `docs/notes/tissue-mask.md`)
tumor_108 keeps 27,839 tiles instead of 10,557, and its sparse copy is 409,518,978 B in 175 requests (19.1 % of
the file).

| Part | Bytes |
|---|---|
| Metadata ranges: header, 9 IFDs, every out-of-line tag value | 1,131,235 |
| Fetched for the metadata: aligned 1 MiB blocks around them, all IFDs being near level ends | about 7.8 MB, 8 requests |
| Mask level (level 6, 14.48 µm/px), whole page / with the coarser levels 7–8 | 715,661 / 944,600 |
| Extraction level (level 1, 0.45 µm/px): 3,863 tiles of 333 region boxes | 294,646,808 |
| The same after merging gaps ≤ 64 KiB: 259 requests | 297,287,104 |
| The rest of the 12 tiles the metadata blocks cut (2 on each of pages 0–5): 12 requests | 153,593 |
| **Fetched in all: 279 requests** | **305,278,871 (14.2 % of the file)** |

The copy takes 0.32 GB on disk. Against the local test server, the fetch took 0.6 s; the whole `data` test,
including the bit-for-bit comparison of all 333 regions and of every tile, about 33 s. Over S3, a range costs
about 0.6–0.7 s of latency on a fresh connection; urllib does not keep connections alive. 279 requests over 8
streams therefore cost about 20 s per slide, plus the transfer: 300 MB at 2–6 MB/s takes 50–150 s. The
prefetcher runs this while the previous slide is extracted, which takes 100–240 s.

## The fallback

A slide whose layout the sparse fetch does not handle is downloaded whole instead, with its MD5 checked. Its
sidecar records `fetch = "whole"`, `md5_verified = true` and the reason (`fallback_reason`), which a later reuse
of the file keeps. It falls back when:

- tifffile cannot parse the file, or its tile data reach past the end of the file;
- OpenSlide cannot open the metadata-only copy, or raises while it plans the slide from the fetched bytes
  (a mask-level tile it cannot decode, say);
- OpenSlide reads the slide as a vendor other than "generic-tiff" or "philips", whose tile reads might not
  follow a simple grid;
- a level does not map to exactly one tiled page;
- a tile-offset table does not match its page's tile grid;
- a level's page is in a compression other than JPEG or JPEG 2000, whose decoder might not refuse an absent tile.

Slides that extraction refuses because of their own properties are handled differently: no tissue, a
resolution coarser than 0.5 µm/px, non-square pixels or no coarse level. The fetcher stops fetching and hands
over what it has, and `extract_slide` raises the same error on the copy. The runner records it at stage
"extract". This matters because the runner stops a run after 3 download failures in a row: three blank
slides must not stop it.

A network error during the parse is never taken for a layout problem. That includes one that tifffile catches:
tifffile 2026.12 catches an `OSError` (and `NetworkUnavailable` is one) while it walks the IFD chain, logs
"invalid offset to page N" and returns fewer pages. The stream keeps the error and the fetch raises it.

Kept slides (`tumor_108`, which stays on disk for `cm smoke`, `cm qc-augment` and the data tests) are always
downloaded whole, MD5-checked. `cm extract --fetch whole` switches the sparse fetch off and downloads every slide
whole, MD5-checked, as before. A sparse copy left at a slide's path by an earlier range run is deleted first,
never reused as the whole file.
