"""v8. Suppress noise on low-detail surfaces and boost only supported line contrast.

Separate the scales important for thin edges and for broader, blurry outlines.
Borrow no source pixels from another generated version.
"""
from qweave import main, Path, sys, cv, np, clip, g, weave


def contour(y,guard,linear,power,stable,skin,err,clarity):
    a = g(y,.60)
    b = g(a,1.22)
    c = g(b,2.30)
    d = g(c,3.67)
    low = g(clip((power-.8)/1.77),.82)
    high = g(clip((power-4.0)/5.5),1.12)
    reliable = (.31+.69*linear)*(.64+.36*stable)
    good = guard*low*reliable*(1.-.26*skin*(1.-high))
    # Broad contours are often visible but compressed to very low contrast.
    # Extend the band when the adjacent, registered frames carry that contour.
    # Reject local colour speckle and non-aligned texture such as moving water.
    coherent = g(stable*(.96-.35*err)*linear,1.7)
    broad = (.52+.78*coherent)*(1.-high)*(.86-.30*skin)
    tone = (.44+.70*(1.-high))*(a-b)+.13*(b-c)
    lift = broad*(.68*(a-b)+.66*(b-c)+.24*(c-d))
    support = g(clip((power-1.9)/2.3),.95)
    cap = 1.9+support*3.5
    result = clarity*good*(tone+lift)
    # A rational soft bound avoids small discontinuities at the gain cap.
    return result/np.sqrt(1.+np.square(result/cap))


def silk(*args):
    return weave(*args,shape=contour)


if __name__ == '__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),
         int(sys.argv[5]),int(sys.argv[6]),cleaner=silk,method='coherent-contour-v8',five=True)
