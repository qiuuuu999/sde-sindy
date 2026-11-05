"""Predicted finite-dt bias of the FD1 estimators (Ito-Taylor / generator expansion).

For dX = b dt + sigma dW, a = sigma sigma^T, generator L f = b.grad f + 1/2 a:Hess f,
E[f(X_{t+dt}) | X_t = x] = sum_n dt^n/n! (L^n f)(x).  With g(y) = (y - x)_i (y - x)_j:
  L g |_{y=x} = a_ij,
  L^2 g |_{y=x} = 2 b_i b_j + ((grad b) a + a (grad b)^T)_ij + (L a)_ij,
so the FD1 diffusion target  dX dX^T / (2 dt)  has conditional mean
  Sigma + dt [ 1/2 b b^T + 1/4 ((grad b) a + a (grad b)^T + L a) ] + O(dt^2),
and the FD1 drift target dX/dt has mean  b + dt/2 L b + O(dt^2).
The closed form of L^2 g is checked against a direct symbolic computation
(check_closed_form).  Second-order terms (dt^2/12 L^3 g, dt^2/6 L^2 b) are
computed directly from the generator for the polynomial systems.
"""
import numpy as np
import sympy as sp


def system_sym(name):
    """Symbols, drift b, diffusion matrix sigma (sympy), as in systems.py."""
    if name == "double_well":
        x = sp.symbols("x1")
        X = [x]
        b = [x / 2 - x ** 3]
        sig = sp.Matrix([[1 + x ** 2 / 4]])
    elif name == "vdp":
        x1, x2 = sp.symbols("x1 x2")
        X = [x1, x2]
        b = [x2, (1 - x1 ** 2) * x2 - x1]
        sig = sp.Rational(1, 2) * sp.diag(1 + sp.Rational(3, 10) * x2, sp.Rational(1, 2) + sp.Rational(1, 5) * x1)
    elif name == "lorenz":
        x1, x2, x3 = sp.symbols("x1 x2 x3")
        X = [x1, x2, x3]
        b = [10 * (x2 - x1), x1 * (28 - x3) - x2, x1 * x2 - sp.Rational(8, 3) * x3]
        s1, s2, s3 = sp.sin(x1), sp.sin(x2), sp.sin(x3)
        sig = sp.Matrix([[1 + s2, 0, s1], [0, 1 + s3, 0], [s1, 0, 1 - s2]])
    else:
        raise KeyError(name)
    return X, sp.Matrix(b), sig


def generator(X, b, a):
    d = len(X)

    def L(f):
        return (sum(b[k] * sp.diff(f, X[k]) for k in range(d))
                + sp.Rational(1, 2) * sum(a[k, l] * sp.diff(f, X[k], X[l])
                                          for k in range(d) for l in range(d)))
    return L


def fd1_bias(name, order=1):
    """Returns (X, Sigma, [B1, B2...], b, [C1, C2...]) where the FD1 diffusion
    target mean is Sigma + dt B1 + dt^2 B2 and the FD1 drift mean is
    b + dt C1 + dt^2 C2 (B: d x d matrices, C: vectors)."""
    X, b, sig = system_sym(name)
    a = sig * sig.T
    d = len(X)
    L = generator(X, b, a)
    J = b.jacobian(X)
    La = a.applyfunc(L)
    B1 = sp.Rational(1, 2) * b * b.T + sp.Rational(1, 4) * (J * a + a * J.T + La)
    Bs = [B1.applyfunc(sp.expand)]
    Cs = [(sp.Rational(1, 2) * b.applyfunc(L)).applyfunc(sp.expand)]
    if order >= 2:
        # direct: E[dX_i dX_j] = sum dt^n/n! L^n g |_{y=x}; target / (2 dt) -> dt^2 L^3 g / 12
        Y = sp.symbols(" ".join(f"y{i + 1}" for i in range(d)))
        Y = list(Y) if d > 1 else [Y]
        sub = dict(zip(X, Y))
        bY, aY = b.subs(sub), a.subs(sub)
        LY = generator(Y, bY, aY)
        B2 = sp.zeros(d, d)
        for i in range(d):
            for j in range(i + 1):
                g = (Y[i] - X[i]) * (Y[j] - X[j])
                f3 = LY(LY(LY(g)))
                B2[i, j] = B2[j, i] = sp.expand(f3.subs(dict(zip(Y, X))) / 12)
        Bs.append(B2)
        Cs.append(b.applyfunc(lambda f: sp.expand(L(L(f)) / 6)))
    return X, (a / 2).applyfunc(sp.expand), Bs, b, Cs


def check_closed_form(name):
    """L^2 g |_{y=x} computed directly == 2 b b^T + J a + a J^T + L a ."""
    X, b, sig = system_sym(name)
    a = sig * sig.T
    d = len(X)
    J = b.jacobian(X)
    L = generator(X, b, a)
    closed = 2 * b * b.T + J * a + a * J.T + a.applyfunc(L)
    Y = sp.symbols(" ".join(f"y{i + 1}" for i in range(d)))
    Y = list(Y) if d > 1 else [Y]
    sub = dict(zip(X, Y))
    LY = generator(Y, b.subs(sub), a.subs(sub))
    ok = True
    for i in range(d):
        for j in range(i + 1):
            g = (Y[i] - X[i]) * (Y[j] - X[j])
            first = sp.simplify(LY(g).subs(dict(zip(Y, X))) - a[i, j])
            direct = LY(LY(g)).subs(dict(zip(Y, X)))
            diff = sp.simplify(sp.expand(direct - closed[i, j]))
            ok &= (first == 0) and (diff == 0)
    return ok


def poly_coeffs(expr, X, E):
    """Coefficients of a polynomial expr over the monomials with exponent rows E;
    raises if expr has a monomial outside E."""
    P = sp.Poly(sp.expand(expr), *X)
    idx = {tuple(int(v) for v in e): i for i, e in enumerate(E)}
    out = np.zeros(len(E))
    for mon, c in P.terms():
        if mon not in idx:
            raise ValueError(f"monomial {mon} not in dictionary")
        out[idx[mon]] = float(c)
    return out


def lambdify(expr, X):
    f = sp.lambdify(X, expr, "numpy")
    return lambda S: np.broadcast_to(np.asarray(f(*[S[:, k] for k in range(S.shape[1])]),
                                                dtype=float), (S.shape[0],))
