import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

# Exact p247 data (dk=15..31)
data = [
    (0.5205, 4.9185), (0.5445, 4.8698), (0.5665, 4.7816), (0.5869, 4.6708),
    (0.6057, 4.5164), (0.6232, 4.3908), (0.6395, 4.1958), (0.6548, 4.0155),
    (0.6691, 3.8510), (0.6826, 3.6166), (0.6953, 3.4285), (0.7073, 3.2074),
    (0.7186, 2.9741), (0.7294, 2.7472), (0.7398, 2.5068), (0.7496, 2.2511),
    (0.7591, 2.0033),
]
data_d1 = [(data[i-1][0], data[i][1]) for i in range(1, len(data))]

def test_fns(label, pts):
    print(f"\n=== {label} ===")
    def rms(fn):
        return math.sqrt(sum((fn(c)-t)**2 for c, t in pts)/len(pts))
    cands = [
        ("5 - 3*((c-0.5)/0.25)^2", lambda c: 5 - 3*max(0,min(1,(c-0.5)/0.25))**2),
        ("5 - 3*((c-0.5)/0.25)^3", lambda c: 5 - 3*max(0,min(1,(c-0.5)/0.25))**3),
        ("5 - 3*((c-0.5)/0.26)^2", lambda c: 5 - 3*max(0,min(1,(c-0.5)/0.26))**2),
        ("5 - 3*(c^4 - 0.5^4)/(0.75^4 - 0.5^4)", lambda c: 5 - 3*max(0,min(1,(c**4 - 0.5**4)/(0.75**4 - 0.5**4)))),
        ("5 - 3*(c^6 - 0.5^6)/(0.75^6 - 0.5^6)", lambda c: 5 - 3*max(0,min(1,(c**6 - 0.5**6)/(0.75**6 - 0.5**6)))),
        ("5 - 3*(c^8 - 0.5^8)/(0.75^8 - 0.5^8)", lambda c: 5 - 3*max(0,min(1,(c**8 - 0.5**8)/(0.75**8 - 0.5**8)))),
        ("5 - 3*(c^8 - 0.5^8)/(0.76^8 - 0.5^8)", lambda c: 5 - 3*max(0,min(1,(c**8 - 0.5**8)/(0.76**8 - 0.5**8)))),
        ("5 - 3*(R-1)/2", lambda c: 5 - 3*max(0,min(1,(c/(1-c)-1)/2))),
        ("5 - 3*(R^2-1)/8", lambda c: 5 - 3*max(0,min(1,((c/(1-c))**2-1)/8))),
        ("5 - 3*(R^1.25-1)/(3^1.25-1)", lambda c: 5 - 3*max(0,min(1,((c/(1-c))**1.25-1)/(3**1.25-1)))),
        ("5 - 3*((R-1)/2)^1.25", lambda c: 5 - 3*max(0,min(1,(c/(1-c)-1)/2))**1.25),
        ("5 - 3*((R-1)/2.15)^1.3", lambda c: 5 - 3*max(0,min(1,(c/(1-c)-1)/2.15))**1.3),
        ("5 - 3*(1 - cos(pi/2*(c-0.5)/0.25))", lambda c: 5 - 3*(1 - math.cos(0.5*math.pi*max(0,min(1,(c-0.5)/0.25))))),
        ("5 - 3*(1 - cos(pi/2*(c-0.5)/0.26))", lambda c: 5 - 3*(1 - math.cos(0.5*math.pi*max(0,min(1,(c-0.5)/0.26))))),
        ("5 - 3*(exp(4*(c-0.5))-1)/(exp(1)-1)", lambda c: 5 - 3*max(0,min(1,(math.exp(4*(c-0.5))-1)/(math.e-1)))),
        ("5 - 3*(exp(6*(c-0.5))-1)/(exp(1.5)-1)", lambda c: 5 - 3*max(0,min(1,(math.exp(6*(c-0.5))-1)/(math.exp(1.5)-1)))),
        ("5 - 3*(exp(8*(c-0.5))-1)/(exp(2)-1)", lambda c: 5 - 3*max(0,min(1,(math.exp(8*(c-0.5))-1)/(math.exp(2)-1)))),
        ("5 - 3*(2*c-1)^2 / 0.5^2", lambda c: 5 - 3*max(0,min(1,(2*c-1)/0.5))**2),
        # Check cubic B-spline / Hermite / 1/(1+exp) / 10*log10(R) (dB!!)
        ("5 - 3*(10log10(R)/4.77)^2", lambda c: 5 - 3*max(0,min(1,(10*math.log10(c/(1-c)))/(10*math.log10(3))))**2),
        ("5 - 3*(10log10(R)/5.0)^2", lambda c: 5 - 3*max(0,min(1,(10*math.log10(c/(1-c)))/5.0))**2),
        ("5 - 3*(log2(R)/log2(3))^2", lambda c: 5 - 3*max(0,min(1,math.log2(c/(1-c))/math.log2(3)))**2),
        # What about tau = 2.0 + 3.0 * (1 - ((c-0.5)/0.25)^2)? (concave vs convex!)
        # What about 5 - 3 * tan(pi*(c-0.5)) / tan(pi*0.25)?
        ("5 - 3*tan(pi*(c-0.5))", lambda c: 5 - 3*max(0,min(1,math.tan(math.pi*max(0,c-0.5))))),
        ("5 - 3*(tan(pi*(c-0.5)))^1.5", lambda c: 5 - 3*max(0,min(1,math.tan(math.pi*max(0,c-0.5))))**1.5),
        # What about (c - 0.5) / (1 - c) = 0..1 on [0.5, 0.75]!!
        ("5 - 3*((2c-1)/(1-c))^1.25", lambda c: 5 - 3*max(0,min(1,(2*c-1)/(2*(1-c))))**1.25),
        # WAIT: what about tau = 5.0 * (2/5)^((c-0.5)/0.25)^2?
        ("5*(2/5)^(((c-0.5)/0.25)^2)", lambda c: 5*(0.4)**(max(0,min(1,(c-0.5)/0.25))**2)),
        ("5*(2/5)^(((c-0.5)/0.26)^2)", lambda c: 5*(0.4)**(max(0,min(1,(c-0.5)/0.26))**2)),
        # What about dec = dec5 + (dec2-dec5) * t? (Wait: linear in dec vs linear in tau!)
        ("dec_lin((c-0.5)/0.25)^2", lambda c: -0.08533333/math.log(0.983078 + (0.958230-0.983078)*max(0,min(1,(c-0.5)/0.25))**2)),
        ("dec_lin((c-0.5)/0.26)^2", lambda c: -0.08533333/math.log(0.983078 + (0.958230-0.983078)*max(0,min(1,(c-0.5)/0.26))**2)),
        ("dec_lin(R in [1,3])", lambda c: -0.08533333/math.log(0.983078 + (0.958230-0.983078)*max(0,min(1,(c/(1-c)-1)/2)))),
        ("dec_lin(R in [1,3.15])", lambda c: -0.08533333/math.log(0.983078 + (0.958230-0.983078)*max(0,min(1,(c/(1-c)-1)/2.15)))),
    ]
    cands.sort(key=lambda x: rms(x[1]))
    for name, fn in cands[:12]:
        print(f"  {rms(fn):.5f} s | {name}")

test_fns("d0: tau(dk) vs cdf(dk)", data)
test_fns("d1: tau(dk) vs cdf(dk-1)", data_d1)
