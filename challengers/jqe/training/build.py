"""Compile a data-only tracer for the pinned, native JQE quantized path."""
import argparse
from pathlib import Path
import subprocess
import tempfile

HERE=Path(__file__).resolve().parent
PIN="331a6e612a038c4a04cf980f7b9482910fd50078"


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    if subprocess.check_output(["git","-C",args.source,"rev-parse","HEAD"],text=True).strip()!=PIN:
        raise ValueError("Expected pinned JQE revision")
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
