"""Lymph-node metastasis detector: a research demo of model M (CAMELYON16/17).

Browse: the CAMELYON16 test slides (all 129 but any technical failure, which assets/summary.json counts) with model
M's score, the threshold decision, the contribution map, the gallery of the highest-contributing tiles and the true
class. Thresholds are shown to 4 significant digits. Score a region: an H&E image is cut into 224 px tiles at
0.5 um/px, encoded with Phikon-v2 on CPU and scored by the release's inference.py. With --local a third tab scores a
whole .tif on disk with the project's own extraction code.

Research only; not a medical device. gradio is imported inside main(), so the functions here run without it."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core  # noqa: E402

INDEX_COLUMNS = ("slide_id", "centre", "class", "prob", "triage", "thumbnail", "map", "gallery")


class Demo:
    """The state of one running demo: the folder (app.py's own, or release/space/), the lazily loaded encoder."""

    def __init__(self, root: Path = HERE, loader=core.load_phikon, local: bool = False):
        self.root, self.loader, self.local = Path(root), loader, local
        self.model_dir = self.root / "model-m"
        self.assets = self.root / "assets"
        self.config = json.loads((self.model_dir / "config.json").read_text())
        self.inference = core.load_inference(self.model_dir)
        self.models = self.inference.load_model_m(self.model_dir)
        self._encoder = None
        with open(self.assets / "index.csv", newline="") as f:
            self.index = {r["slide_id"]: r for r in csv.DictReader(f)}
        summary = self.assets / "summary.json"
        self.summary = json.loads(summary.read_text()) if summary.is_file() else None

    def browse_note(self) -> str:
        """The number of slides shown and of the test slides left out as technical failures (assets/summary.json)."""
        n = len(self.index)
        if not self.summary:
            return f"{n} CAMELYON16 test slides."
        failed = self.summary.get("technical_failures") or []
        return (f"{n} CAMELYON16 test slides" + (f"; {len(failed)} left out as technical failures (no features, no "
                                                  f"score): {', '.join(failed)}." if failed else "."))

    # --- browse (needs no encoder and no token) ---
    def browse_rows(self) -> list[list]:
        """One row per slide, highest score first: slide, score, decision, true class, centre."""
        rows = sorted(self.index.values(), key=lambda r: -float(r["prob"]))
        return [[r["slide_id"], round(float(r["prob"]), 4), r["triage"], r["class"], int(r["centre"])] for r in rows]

    def browse_detail(self, slide_id: str) -> tuple[str | None, str | None, str | None, str]:
        """(thumbnail, map, gallery, text) of a slide; paths absolute."""
        r = self.index.get(slide_id)
        if r is None:
            return None, None, None, "Select a slide in the table."
        t = self.config["thresholds"]["triage"]
        text = (f"**{slide_id}**: model M score {float(r['prob']):.3f}; triage threshold {t:.4g}: "
                f"**{r['triage']}**. True class: **{r['class']}** (centre {r['centre']}).")
        return tuple(str(self.assets / r[k]) for k in ("thumbnail", "map", "gallery")) + (text,)

    # --- score a region ---
    def encoder(self):
        if self._encoder is None:
            self._encoder = self.loader(self.config["encoder"]["revision"])
        return self._encoder

    def score_region(self, image, mpp: float | None, progress=None) -> tuple[str, object]:
        """(message, overlay image or None). Every refusal is a message, never an exception."""
        if image is None:
            return "Upload an H&E image of a region first.", None
        mpp = core.DEFAULT_MPP if mpp is None else float(mpp)
        try:
            region = core.tile_region(image, mpp)
        except core.DemoError as e:
            return str(e), None
        try:
            model = self.encoder()
        except core.EncoderUnavailable as e:
            return str(e), None
        feats = core.encode_tiles(model, region["tiles"], progress=progress)
        res = core.score_features(self.inference, self.models, self.config, feats)
        overlay, limit = core.contribution_overlay(region["image"], region["coords"], res["contributions"])
        t = self.config["thresholds"]["triage"]
        msg = (f"Probability of tumour: **{res['prob']:.3f}** from {len(feats)} tissue tiles of "
               f"{region['n_grid']} ({region['rows']} x {region['cols']}). Triage threshold for whole slides: "
               f"{t:.4g}; this region would be {'above' if res['flagged'] else 'below'} it.\n\n"
               f"*{core.CAVEAT}.* Overlay: red pushes towards tumour, blue against; colour range "
               f"+/-{limit:.3f} (contribution to the logit).")
        return msg, overlay

    # --- local mode ---
    def score_local(self, tif: str | None, extract_fn=None) -> tuple[str, str | None]:
        """Score a whole .tif with the project's own extraction (raw Phikon-v2 variant only): (message, map PNG)."""
        if not tif:
            return "Give the path of a whole-slide .tif.", None
        from camelyon_mil import explain, store

        work = Path(tempfile.mkdtemp(prefix="demo-local-"))
        h5 = work / "slide.h5"
        try:
            (extract_fn or self._extract)(Path(tif), h5)
        except core.EncoderUnavailable as e:
            return str(e), None
        feats = store.read_features(h5, "phikon_raw")
        res = core.score_features(self.inference, self.models, self.config, feats)
        coords, tile0 = store.read_coords(h5)
        attrs = store.read_attrs(h5)
        npz = {"coords0": coords, "tile_size0": tile0, "mpp0": attrs["mpp0"], "mask_mpp": attrs["mask_mpp"],
               "contrib": res["contributions"]}
        png = explain.contribution_map(h5, npz, work / "map.png")
        t = self.config["thresholds"]["triage"]
        return (f"Score of the slide: **{res['prob']:.3f}** from {len(feats)} tiles; triage threshold {t:.4g}: "
                f"**{'flagged' if res['flagged'] else 'not flagged'}**."), str(png)

    def _extract(self, tif: Path, out: Path) -> None:
        from camelyon_mil import encoders, extract

        try:
            enc = encoders.PhikonV2(revision=self.config["encoder"]["revision"])
        except Exception as e:
            raise core.EncoderUnavailable(core.ENCODER_UNAVAILABLE) from e
        extract.extract_slide(tif, "local", out, {"phikon": enc}, extract.ExtractOptions(macenko=False))


def build(demo: Demo):
    import gradio as gr

    with gr.Blocks(title="Lymph-node metastasis detector (research demo)") as ui:
        gr.Markdown("# Lymph-node metastasis detector (research demo)\n"
                    "Research only, **not a medical device**. The author is a physician, not a pathologist.")
        with gr.Tab("Browse the test slides"):
            table = gr.Dataframe(value=demo.browse_rows(), interactive=False,
                                 headers=["slide", "score", "decision", "true class", "centre"])
            info = gr.Markdown(demo.browse_note() + " Select a slide in the table (click a column header to sort).")
            with gr.Row():
                thumb, cmap = gr.Image(label="slide"), gr.Image(label="contribution map")
            gal = gr.Image(label="highest-contributing tiles")

            def pick(evt: gr.SelectData):
                row = evt.row_value if getattr(evt, "row_value", None) else demo.browse_rows()[evt.index[0]]
                a, b, c, text = demo.browse_detail(str(row[0]))
                return a, b, c, text

            pick.__annotations__ = {"evt": gr.SelectData}      # postponed annotations hide it from gradio
            table.select(pick, None, [thumb, cmap, gal, info])
        with gr.Tab("Score a region"):
            gr.Markdown("Upload an RGB image of an H&E region (at most 400 tiles of 112 um in its whole grid, glass "
                        "included: about 2.2 mm square at most) and its resolution. It is scored on CPU; the first "
                        "request downloads the Phikon-v2 encoder from Hugging Face. "
                        + core.CAVEAT + ".")
            with gr.Row():
                img = gr.Image(type="pil", label="H&E region")
                with gr.Column():
                    mpp = gr.Number(value=core.DEFAULT_MPP, label="micrometres per pixel")
                    go = gr.Button("Score")
            out_msg, out_img = gr.Markdown(), gr.Image(label="contribution overlay")
            def run_region(i, m, progress=gr.Progress()):  # noqa: B008  (gradio finds the tracker by its default)
                return demo.score_region(i, m, lambda f: progress(f))

            go.click(run_region, [img, mpp], [out_msg, out_img])
        if demo.local:
            with gr.Tab("Score a slide on disk (local)"):
                path = gr.Textbox(label="path of a whole-slide .tif")
                go2 = gr.Button("Score")
                msg2, map2 = gr.Markdown(), gr.Image(label="contribution map")
                go2.click(demo.score_local, path, [msg2, map2])
    return ui


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--local", action="store_true", help="add a tab that scores a whole .tif on disk "
                                                          "(needs the camelyon_mil package)")
    ap.add_argument("--root", type=Path, default=HERE, help="folder with model-m/ and assets/ (default: here)")
    args = ap.parse_args(argv)
    build(Demo(args.root, local=args.local)).launch()


if __name__ == "__main__":
    main()
