"""Check real and imaginary phasor derivatives against an independent RZF calculation."""
import numpy as np
from surrogate import jacobian, channel

step = 1e-5
def response(s, hc):
    """Batched components, computed without surrogate.components."""
    H, T = hc[:, :s.k], hc[:, s.k:]
    gram = H @ H.conj().transpose(0, 2, 1) + s.k*s.noise*np.eye(s.k)
    W = np.linalg.solve(gram,H).conj().transpose(0,2,1)
    W /= np.maximum(np.linalg.norm(W,axis=(1,2))[:,None,None], 1e-12)
    power = abs(H @ W)**2
    signal = np.diagonal(power,axis1=1,axis2=2).copy()
    idx = np.arange(s.k)
    power[:,idx,idx] = 0
    rates = np.log2(1 + signal/(power.sum(axis=2)+s.noise))
    return np.column_stack([rates,(abs(T @ W)**2).sum(axis=2)])

def check(s, state, rician):
    p, theta = state[:s.dp], state[s.dp:]
    # Directly calculate physical link responses using the archive's path draws.
    pos = s.centers + s.span*p.reshape(s.m,2)
    direct = (s.cd[:,:,None]*np.exp(2j*np.pi*(s.ud@pos.T))).sum(axis=1)
    G = s.br_coeff @ np.exp(2j*np.pi*(s.ub@pos.T))
    if rician:
        ref = (299792458/3.5e9)/(4*np.pi)*100**(-1.1)*10**(-1)
        eta, gain = 1/ref, 0.8/ref
    else:
        eta, gain = 0.25, s.l**(-0.5)
    np.testing.assert_allclose([s.direct_gain,s.ris_gain],[eta,gain],rtol=1e-13)
    # Explicit rank-one channel coefficients. No derivative code is used here.
    delta = gain*np.array([np.outer(s.ru[:,l],G[l]) for l in range(s.l)])
    h = eta*direct + gain*((s.ru*np.exp(2j*np.pi*theta))@G)
    cached = channel(s,p)
    np.testing.assert_allclose(cached[1], delta,rtol=1e-10,atol=1e-12)
    comp,J = jacobian(s,p,theta,cached)
    np.testing.assert_allclose(comp,s.evaluate_components(state[None])[0],rtol=1e-9,atol=1e-10)
    np.testing.assert_allclose(comp,response(s,h[None])[0],rtol=1e-9,atol=1e-10)
    dirs = np.stack([delta,1j*delta],axis=1).reshape(-1,*h.shape)
    Jfd = ((response(s,h+step*dirs)-response(s,h-step*dirs))/(2*step)).reshape(J.shape)
    err = np.linalg.norm(J-Jfd)/np.linalg.norm(Jfd)
    assert err < 1e-6, err
    return float(err), int(J.size)

