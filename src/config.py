from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT_DIR / "output"
ASSETS_DIR = ROOT_DIR / "assets"


@dataclass(frozen=True)
class RenderConfig:
    width: int = 1088
    height: int = 1920
    fps: int = 30
    seconds: int = 75
    seed: int = 42
    greeting: str = "MERRY CHRISTMAS"
    recipients: str = "To our Manager & Team"
    output_file: Path = OUTPUT_DIR / "xmas_tree.mp4"
    use_native_scripts: bool = False