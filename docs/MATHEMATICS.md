# Mathematical foundations

## Phase 1 reproducibility check

A pseudorandom number generator uses internal state to produce a sequence. A seed initializes that state. The smoke run samples Python, NumPy, and CPU PyTorch once, restores the generators to the same seed, and checks that each generator repeats its own sample. Each library uses its own generator.

The seed range is \(0 \le s \le 2^{32}-1\), which matches the range accepted by NumPy's global seeding API. PyTorch deterministic algorithm mode requests deterministic implementations. Exact reproducibility can depend on the package versions and platform. [PyTorch reproducibility notes](https://docs.pytorch.org/docs/stable/notes/randomness.html)

## Planned forecast distribution

With component weights \(w_k=\operatorname{softmax}(z)_k\), means \(\mu_k\), and scales \(\sigma_k>0\), the mixture CDF is

$$
F(x)=\sum_k w_k\,\Phi\!\left(\frac{x-\mu_k}{\sigma_k}\right),
\qquad \sum_k w_k=1.
$$

A central \(1-\alpha\) interval uses the mixture quantiles at probabilities \(\alpha/2\) and \(1-\alpha/2\). To compute them, solve \(F(x)=p\) for each probability. The mixture mean for point error is \(\sum_k w_k\mu_k\).

## Planned scoring

For an issued distribution with independent draws \(X,X'\sim F\) and an observed target \(y\), CRPS is

$$
\operatorname{CRPS}(F,y)=\mathbb E|X-y|-\tfrac12\mathbb E|X-X'|.
$$

Define \(A(d,s)=2s\phi(d/s)+d[2\Phi(d/s)-1]\), the mean absolute value of a normal random variable with mean \(d\) and scale \(s\). For Gaussian mixtures, conditioning each expectation on its component gives

$$
\operatorname{CRPS}(F,y)=
\sum_i w_i A(y-\mu_i,\sigma_i)
-\tfrac12\sum_{i,j}w_iw_j A\!\left(\mu_i-\mu_j,\sqrt{\sigma_i^2+\sigma_j^2}\right).
$$

Here \(\phi\) and \(\Phi\) are the standard normal density and CDF. Lower CRPS is better. [Proper scoring rules by Gneiting and Raftery](https://doi.org/10.1198/016214506000001437) and [Gaussian mixture CRPS by Grimit et al.](https://doi.org/10.1256/qj.05.235)
