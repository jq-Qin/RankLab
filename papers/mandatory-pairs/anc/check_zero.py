"""Cross-check the four zero-quantile tests against full observation groups."""
from fractions import Fraction as Q
from itertools import product

import line_audit as line


def run():
    s=[(0,),(1,),(2,),(0,1),(0,2),(1,2)]
    n=pos=0
    for i,j in [(1,1),(2,1),(1,2),(2,2),(3,1),(1,3)]:
        for v in product(s,repeat=i+j):
            a,b=v[:i],v[i:]
            seen={}
            any_change=False
            for rows,cols in product(product(*a),product(*b)):
                d=[abs(x-y) for x in rows for y in cols]
                k=tuple(d[1:])
                if seen.setdefault(k,min(d))!=min(d):
                    any_change=True
            fr,gr=line.nearest(a,b)
            assert ((1 in fr),((1,1) in gr))==(any_change,any_change)
            assert line.interpolated(a,b,Q(0))==(any_change,any_change)
            n+=1
            pos+=int(any_change)
    return {"grids": n, "positive": pos}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    print(run())
