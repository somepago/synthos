"""Fast tests of the experimental controls. No weights or network required."""

from types import SimpleNamespace
import json

from PIL import Image
import pytest
import torch

from synthos.cli import parse_args, run_scene
from synthos.conditioning import Condition, splice
from synthos.engine import Engine, output_size, schedule


def test_strict_splice_replaces_only_language_weights():
    vl = SimpleNamespace(language_model=torch.nn.Linear(5, 3), visual=torch.nn.Linear(3, 5))
    before = vl.visual.weight.clone()
    language = torch.nn.Linear(5, 3)
    splice(vl, language)
    assert torch.equal(vl.language_model.weight, language.weight)
    assert torch.equal(vl.visual.weight, before)
    with pytest.raises(RuntimeError):
        splice(vl, torch.nn.Identity())


def test_vision_dropout_multiple_images_and_template():
    mask = torch.tensor([False, True, True, False, False, True, True, False])
    original = Condition(torch.arange(8).view(8, 1), mask)
    state = torch.random.get_rng_state()
    assert original.thin(0, 7) is original
    assert original.thin(1, 7).features[:, 0].tolist() == [0, 3, 4, 7]
    sample = original.thin(0.5, 7)
    assert sample.image_rows.sum() == 2
    assert sample.features[:, 0].tolist() == sorted(sample.features[:, 0].tolist())
    assert torch.equal(sample.features, original.thin(0.5, 7).features)
    assert torch.equal(state, torch.random.get_rng_state())


def test_geometry_and_schedule():
    assert output_size((600, 400), 768) == (768, 512)
    assert output_size((768, 768), 768) == (768, 768)
    assert schedule(8, 3) == schedule(8, 0)[3:]
    assert schedule(8, 7) == [0.125]
    with pytest.raises(ValueError):
        schedule(8, 8)


def test_actual_flow_schedule_and_matched_noise():
    from diffusers import FlowMatchEulerDiscreteScheduler

    class Pipe:
        scheduler = FlowMatchEulerDiscreteScheduler(shift=3.0)
        transformer = SimpleNamespace(in_channels=16)

        def __call__(self, *, latents, sigmas, **kwargs):
            self.scheduler.set_timesteps(sigmas=sigmas)
            return SimpleNamespace(images=[latents])

    engine = Engine.__new__(Engine)
    engine.pipe, engine.device = Pipe(), "cpu"
    cond = Condition(torch.zeros(1, 3), torch.tensor([False]))
    noise, full = engine.draw(cond, (32, 48), steps=8, skip=0, seed=42)
    clean = torch.ones_like(noise)
    mixed, tail = engine.draw(cond, (32, 48), steps=8, skip=5, seed=42, clean=clean)
    assert tail == full[5:]
    assert tail[0] == pytest.approx(9 / 14)
    assert torch.allclose(mixed, (1 - tail[0]) * clean + tail[0] * noise)


@pytest.mark.parametrize(
    "bad",
    [
        ["--skip", "8"],
        ["--dropout", "-0.1"],
        ["--layer", "36"],
        ["--layer", "20", "20"],
        ["--steps", "0"],
        ["--seed", "4", "4"],
        ["--mode", "text", "--dropout", "0.2"],
    ],
)
def test_invalid_runs_fail_before_loading(tmp_path, bad):
    path = tmp_path / "test.png"
    path.touch()
    with pytest.raises(SystemExit):
        parse_args([str(path), *bad])


def test_cli_comparison_writes_pixels_and_manifest(tmp_path):
    class FakeEngine:
        def conditions(self, images, prompt, layers, max_pixels):
            return {
                layer: Condition(torch.zeros(3, 1), torch.tensor([False, bool(images), False]))
                for layer in layers
            }

        def clean_latent(self, image, size):
            return 1

        def draw(self, cond, size, **kwargs):
            return Image.new("RGB", size, "red"), [1, 0]

    src = tmp_path / "pair.png"
    Image.new("RGB", (80, 120)).save(src)
    flags = [
        str(src),
        "--out",
        str(tmp_path),
        "--mode",
        "both",
        "--skip",
        "0",
        "3",
        "--dropout",
        "0",
        "1",
        "--size",
        "96",
    ]
    run_scene(FakeEngine(), src, parse_args(flags))
    folder = tmp_path / "pair"
    meta = json.loads((folder / "run.json").read_text())
    assert len(meta["runs"]) == 6
    assert {r["rows"] for r in meta["runs"]} == {2, 3}
    for r in meta["runs"]:
        with Image.open(folder / r["output"]) as im:
            assert im.size == (64, 96)
    with pytest.raises(SystemExit):
        parse_args(flags)


def test_contact_sheet(tmp_path):
    from synthos.gallery import contact_sheet

    Image.new("RGB", (64, 48), "green").save(tmp_path / "image.png")
    row = {
        "condition": "vision",
        "layer": 34,
        "dropout": 0.85,
        "seed": 42,
        "sigmas": [1, 0.5, 0],
        "output": "image.png",
    }
    (tmp_path / "run.json").write_text(json.dumps({"runs": [row] * 4}))
    sheet = contact_sheet(tmp_path)
    assert sheet.size == (960, 736)
    assert sheet.getpixel((160, 160)) == (0, 128, 0)
