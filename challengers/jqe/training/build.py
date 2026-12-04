"""Compile a data-only tracer for the pinned, native JQE quantized path."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tarfile
import tempfile

HERE=Path(__file__).resolve().parent
ARCHIVE_SHA="17c435e839443c60a19f4626294a2267b75657b1d65d507ef04544dbbc286ed2"


def check_source(source):
    archive=HERE.parent/"upstream-src.tar.gz"
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=ARCHIVE_SHA:
        raise ValueError("Unexpected JQE source archive")
    with tarfile.open(archive,"r:gz") as tar:
        for member in tar.getmembers():
            if member.isfile() and member.name.startswith("engine/src/"):
                if (source/member.name).read_bytes()!=tar.extractfile(member).read():
                    raise ValueError(f"Changed JQE source file {member.name}")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    check_source(args.source)
    src=args.source/"engine/src"
    code=(src/"nnue.cpp").read_text()
    at="    if (L2p == 32) {\n        // The four output vectors"
    if code.count(at)!=1:
        raise ValueError("Unexpected JQE quantized evaluator")
    code='extern "C" void save_jqe_hidden(const float*, float);\n'+code.replace(at,
        "    if (L1 != 16) std::abort();\n    save_jqe_hidden(h1, 0.5f*float(us[F]-them[F])/float(QF));\n"+at)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        native=Path(temp)/"nnue.cpp"
        native.write_text(code)
        subprocess.run(["g++","-O3","-DNDEBUG","-std=c++20","-mavx2","-mfma","-I",src,
                        HERE/"extract.cpp",native,src/"position.cpp",src/"tables.cpp",src/"eval.cpp",
                        "-o",args.out],check=True)


if __name__=="__main__":
    main()
