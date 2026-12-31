"""V21. Identical pre-encode frames as V20. Change only the H.264 CRF."""
from qchroma import Path,sys,main,render


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),
         int(sys.argv[5]),int(sys.argv[6]),cleaner=render,method='chroma-master-v21',five=True,crf=5)
