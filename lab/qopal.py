"""V31. Matched subpixel estimate and a cap on diffuse contrast gain."""
from functools import partial
from qporcelain import build
from qdual import dual,Path,sys

if __name__=='__main__':
    dual(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),
         int(sys.argv[5]),int(sys.argv[6]),builder=partial(build,relief=1.,matte=.32),
         method='paired-diffuse-limit-v31')
