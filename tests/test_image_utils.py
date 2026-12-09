import io

from PIL import Image

from check_reader.image_utils import prepare_image


def test_katta_rasm_kichrayadi(tmp_path):
    path = tmp_path / "katta.png"
    Image.new("RGBA", (4000, 3000)).save(path)  # RGBA: JPEG'ga o'tkazishni ham tekshiramiz
    out = Image.open(io.BytesIO(prepare_image(path)))
    assert max(out.size) == 1600
    assert out.size == (1600, 1200)  # proporsiya saqlangan
    assert out.format == "JPEG"


def test_kichik_rasm_kattalashmaydi(tmp_path):
    path = tmp_path / "kichik.jpg"
    Image.new("RGB", (400, 800)).save(path)
    out = Image.open(io.BytesIO(prepare_image(path)))
    assert out.size == (400, 800)
