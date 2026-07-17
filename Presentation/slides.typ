#import "@preview/typslides:1.3.4": *

// Project configuration
#show: typslides.with(
  ratio: "16-9",
  theme: rgb("A51E37"),
  font: "Fira Sans",
  font-size: 24pt,
  link-style: "color",
  show-progress: true,
)

// The front slide is the first slide of your presentation
#front-slide(
  title: "Physics-informed Gaussian Operators",
  subtitle: "Half-Time Meeting",
  authors: "Luis Gindorf, Tim Weiland, Philipp Hennig",
)

#slide(title: "Refresher: The Setting")[
  - Some parameter space $PP = RR^(d_p)$
  - Some function space $UU: XX arrow RR$ on domain $XX = TT times SS^(d_s)$
  - Goal: Learn functional $F: PP arrow UU$, based on data $(P_"train", X_"train", y)$
  - where $y$ is $F(p in P_"train")(x in X_"train")$
]

#slide(title: "The Model")[
  - Define multiplicative prior over $(PP,XX)$:
  $ m(p,x) = m_P(p) dot m_X(x) $
  $ k((p,x),(p',x')) = k_P(p,p') dot k_X(x,x') $
  - Apply standard GP inference
  - Gram matrices have Kronecker structure:
  $ K((P,X),(P',X')) = K_P (P,P') times.o K_X (X,X') $
  $=>$ Leads to efficient implementation
]

#slide(title: "Kronecker Linear Operator")[
  - Implement a Kronecker product linear operator as extension to #link("https://github.com/patrick-kidger/lineax")[lineax]
  - ```python Kronecker(A,B)``` never instantiates the dense matrix
  - ```python Kronecker(A,B).T = Kronecker(A.T,B.T)```
  - ```python Kronecker(A,B).mv(v)``` via the vec-trick
  - ```python Kronecker(A,B) @ C``` vmaps over previous case
  - ```python Kronecker(A,B) @ Kronecker(C,D) = Kronecker(AC,BD)``` (mixed-product propety)
  - ```python Kronecker(A,B)⁻¹v``` uses vec-trick and linear systems ```python A⁻¹Z```, ```python B⁻¹Z```
  - ```python Kronecker(A,B)⁻¹ @ C``` vmaps over previous case
  - ```python Kronecker(A,B)⁻¹ @ Kronecker(C,D) = Kronecker(A⁻¹C, B⁻¹D)```
]

#slide(title: "Conditioning on Data")[
  - Compute $K_(p p) = K_P (P_"train", P_"train")$ and $K_(x x) = K_X (X_"train", X_"train")$
  - Compute $L_(p p) = "cholesky"(K_(p p))$ and $L_(x x) = "cholesky"(K_(x x))$
  - ```python L_data = Kronecker(L_pp, L_xx)```
  #framed(title: "Assume zero measurement noise")[
    Such that $Sigma^(-1) = (K_(p p) times.o K_(x x))^(-1) = L_"data"^(-1) L_"data"^(-T)$ preserves Kronecker structure
  ]
  - Also precompute data residual
]

#slide(title: "Parameter optimization")[
  - Kernel for $PP$ must learn complex mapping
  $=>$ Use deep kernel learning
  $ k_P(p,p') = k_"base" (phi_theta(p), phi_theta(p')) $
  with $phi$ some mlp network
  - Fit network parameters $theta$ and prior hyperparameters jointly via minimizing NLL on the training data
  - SGD, lr schedule, all the usual deep learning stuff
  - Implemented with equinox and optax
]

#slide(title: "Prediction")[
  ```python
  Kata = Matrix(kernel_A.cross_covariance(test_inputs_A, A))
  Kbtb = Matrix(kernel_B.cross_covariance(test_inputs_B, B))
  K_test_train = Kronecker(Kata, Kbtb)
  L_inv_res = solve_with_L11(residual_data)
  L_inv_K_train_test = solve_with_L11(K_test_train.T)
  mean_update = L_inv_K_train_test.T @ L_inv_res
  if dense:
    cov_update = L_inv_K_train_test.T @ L_inv_K_train_test
  else:
    cov_update = L_inv_K_train_test.squared_sum()
  mean = prior_mean(test_inputs_A, test_inputs_B) + mean_update
  cov = prior_cov(test_inputs_A, test_inputs_B, dense) - cov_update
  return GaussianDistribution(loc=mean, scale=cov)
```]

#slide(title: "Functional Conditoning")[
  - Can also condition on linear functionals $L: u in UU mapsto L[u] in RR^l$
  - Analogous to linpde-gp:
  $ L[m_X] = L[x mapsto m_X(x)] $
  $ K_X (X,L) = (x mapsto L[x' mapsto k_X (x,x')])(X) $
  $ dots $
  - Interpret these as just more data Gram matrices
  - Incorporate into prediction via block Cholesky decomposition
]

#slide(title: "Introductory example")[
  - 1D wave equation
  - Parameter space: Wave speed PDE parameter
  - Just Matern Kernels, no DKL
  - Functionals:
    - Middle node always has value 0
    - Boundary values are equal
    - Boundary derivatives ae equal
  - Results: See notebook
    - Approach works
    - Tractable even on CPU
    - Functionals constrict variance
]

#slide(title: "Questions/Outlook")[
  - Should I allow observation noise (with inevitable efficiency hits)? (can solve with $Sigma^(-1)$ via EVD, but Kronecker structure is still lost)
  - What about splitting the kernels further?
    i.e. $K_X = K_T dot K_(S_1) dot K_(S_2)$
  - Comparison against FNO/PINO/PINN?
  - Application: SBI, e.g. amortized simulator for GW inference
  - What should the API be oriented on:
    - Standard GP Inference: ```python posterior.predict(P_test, X_test)```
    - Or probabilistic currying: ```python posterior.evaluate(P_test)(X_test)```
]
