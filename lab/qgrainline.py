"""V24. V23 pixels with the same CRF5 encoding control as V21."""
from qstrand import Path,sys,main,render


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),
         int(sys.argv[5]),int(sys.argv[6]),cleaner=render,method='directional-crf5-v24',five=True,crf=5)
