"""本地漫画朝向核验。SQLite 与入口脚本放在一起，模型和依赖使用本机缓存。"""

import os
from pathlib import Path
import sys

HOME = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "ComicOrientation"
PROJECT = Path(__file__).absolute().parent.parent
LIBRARY = PROJECT.parent

sys.path[:0] = [str(HOME / "directml"), str(HOME / "packages")]
