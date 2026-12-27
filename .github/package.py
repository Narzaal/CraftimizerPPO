"""Build the versioned download and the Dalamud index from the Release output."""
from pathlib import Path
import json
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NAME = "CraftimizerPPO"
SOURCE = ROOT / "Craftimizer" / "bin" / "Distribution" / NAME / "latest.zip"
RAW = "https://raw.githubusercontent.com/Narzaal/CraftimizerPPO/main/"
REQUIRED = {
    NAME + ".dll", NAME + ".json", NAME + ".deps.json",
    "Craftimizer.Solver.dll", "Craftimizer.Simulator.dll", "Microsoft.ML.OnnxRuntime.dll",
    "onnxruntime.dll", "raphael_bindings.dll", "data/policy.onnx", "data/vecnorm.json",
}


def main():
    with zipfile.ZipFile(SOURCE) as src:
        manifest = json.loads(src.read(NAME + ".json"))
        if manifest["InternalName"] != NAME or not REQUIRED.issubset(src.namelist()):
            raise ValueError("Unexpected plugin identity or missing runtime files")
        for file in ("data/policy.onnx", "data/vecnorm.json"):
            if src.read(file) != (ROOT / "Craftimizer" / file).read_bytes():
                raise ValueError(f"Stale model file: {file}")
        version = manifest["AssemblyVersion"]
        target = ROOT / "dist" / f"{NAME}-{version}.zip"
        target.parent.mkdir(exist_ok=True)
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as out:
            for name in src.namelist():
                if name.endswith((".dll", ".json", ".onnx")):
                    out.writestr(name, src.read(name))
            out.write(ROOT / "LICENSE", "LICENSE")
    with zipfile.ZipFile(target) as package:
        if package.testzip() or not REQUIRED.issubset(package.namelist()):
            raise ValueError("Corrupt download")
    url = RAW + target.relative_to(ROOT).as_posix()
    manifest.update(DownloadLinkInstall=url, DownloadLinkUpdate=url,
                    DownloadLinkTesting=url, IsHide=False, IsTestingExclusive=False,
                    DownloadCount=0, LastUpdate=int(time.time()))
    (ROOT / "repo.json").write_text(json.dumps([manifest], indent=2) + "\n", encoding="utf-8")
    print(url)


if __name__ == "__main__":
    main()
