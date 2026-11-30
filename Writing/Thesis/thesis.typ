#import "tuebingen_cs_thesis_typ/colortheme_tueai.typ": *
#import "tuebingen_cs_thesis_typ/tuebingen_cs_thesis.typ": makeTueAIfrontmatter, thesis_template

// Uncomment for final version
//#import "@preview/drafting:0.2.2": inline-note, margin-note, set-margin-note-defaults
//#set-margin-note-defaults(side: left)

#import "@preview/acrostiche:0.7.0": *
#import "@preview/diverential:0.3.0": *
#import "@preview/physica:0.9.8": *

// Custom rules & layout

// Citation style
#set cite(style: "custom-style.csl")

// Equation numbering
#set math.equation(numbering: "(1)")

// Do not wrap inline-math
#let no-break(eq) = box(layout(size => {
  let w = measure(eq, ..size).width
  box(width: w, eq)
}))
#show math.equation.where(block: false): no-break
// More space between matrix/vector rows
#set math.mat(row-gap: 0.5em)
#set math.vec(gap: 0.4em)

// Custom operators
#let diag = math.op("diag")

// Tü Colors
#let TUred = rgb(165, 30, 55)
#let TUgold = rgb(180, 160, 105)
#let TUdark = rgb(50, 65, 75)
#let TUgray = rgb(175, 179, 183)

#show link: it => text(fill: black, it)


#let hash-link(hash) = {
  let repo = "https://github.com/lugin100/Master-Thesis/tree/"
  link(repo + hash, " Hash #" + hash)
}

// Metadata
#show: thesis_template.with(
  _degree: "master",
  _language: "english",
  _thesistitle: "Physics-informed Gaussian Operators",
  _thesisauthor: "Luis Gindorf",
  _studentid: "6951807",
  _degreecourse: "Machine Learning",
  _advisors: "Tim Weiland",
  _examinerone: "Prof. Dr. Philipp Hennig",
  _examinertwo: "Prof. Dr. Jakob Macke",
  _startdate: datetime(day: 30, month: 05, year: 2026),
  _submissiondate: datetime(day: 30, month: 11, year: 2026),
  _abstractenglish: [
    The simulation of dynamical systems has been an important tool across many scientific and engineering fields in the past decades @simulation-ubiquity @pde-applications. Recently, simulation has gained additional relevance through the rise of machine learning methods for inverse problems that require large quantities of simulated data @inverse-problems @SBI-General. As classical numerical methods are often prohibitively expensive to satisfy this requirement,  surrogate machine learning models for simulation have gained popularity @NR-Cost @GW-Surrogates-General.
    These promise amortization over training data for quick inference, but often lack physical grounding and error estimates or guarantees.
    The central contribution of this work is a novel algorithm for amortized Gaussian inference of PDE trajectories that additionally incorporates physical information. Amortization over large training datasets is made scalable through efficient implementation that exploits Kronecker structures. The model can incorporate domain knowledge, is differentiable and provides a structured uncertainty estimate.
    Incorporated physical information improves the prediction accuracy (RMSE) by up to $35%$ in three tested settings and provides physical grounding, better calibration and generalization to out-of-distribution data.
    The model has an interpretation as an operator learning model, and performs competitively to the popular Fourier neural operator architecture across two different data scales when incorporating physical information.
    As such, it is a promising method for PDE operator surrogate modelling. One such application is demonstrated in the field of gravitational wave surrogate modelling, where it enables a novel modelling approach. #pagebreak()
  ],
  _abstractgerman: [Die Simulation dynamischer Systeme ist bereits seit mehreren Jahrzehnten ein wichtiges Werkzeug in Wissenschaft und Ingeneurswesen @simulation-ubiquity @pde-applications. In den letzten Jahren ist die Bedeutung von Simulationen durch das Aufkommen von Methoden des maschinellen Lernens für inverse Probleme, die große Mengen simulierter Daten benötigen, weiter gestiegen @inverse-problems @SBI-General. \
  Da klassische numerische Methoden häufig zu rechenintensiv für dessen Bereitstellung sind, haben auf maschinellem Lernen basierende Surrogatmodelle an Bedeutung gewonnen @NR-Cost @GW-Surrogates-General. Diese versprechen schnelle Inferenz durch Amortisierung über Trainingsdaten, sie entbehren aber häufig physikalischer Fundierung und Fehlergarantien oder -schätzungen. Der zentrale Beitrag dieser Arbeit is ein neuer Algorithmus für amortisierte Gauß'sche Inferenz von Trajektorien partieller Differentialgleichungen, der zusätzlich physikalische Informationen einbeziehen kann. Die Amortisierung wird durch eine effiziente Implementierung, die Kronecker-Strukturen ausnutzt, ermöglicht. Das Model kann Domänenwissen einbinden, ist differenzierbar und liefert eine strukturierte Unsicherheitsschätzung. Einfließende physikalische Informationen verbessern die Genauigkeit (RMSE) des Modells um bis zu $35%$ in drei getesteten Problemstellungen. Außerdem liefern sie physikalische Fundierung, verbesserte Kalibrierung und Generalisierung zu Daten außerhalb der Trainingsverteilung. Der Algorithmus kann als Modell zum Lernen von Operatoren interpretiert werden und bietet eine vergleichbare Leistung zu den poulären _Fourier Neural Operators_ in zwei verschiedenen Skalen von Trainingsdaten, wenn er zusätzlich physikalische Informationen verwendet. Daher bietet er eine vielversprechende Methode für die Modellierung von Differentialgleichungsoperatoren. Eine solche Anwendung ist sind Surrogatmodelle für Gravitationswellen, wo er einen neuartigen Modellierungsansatz ermöglicht.],
  _acknowledgments: [
  My first and foremost _thank you_ goes out to Tim, who has proven much patience and support while supervising me. Additionaly, I am very grateful to you for coming up with this research idea that is so well-aligned with my interests. \
  I also want to say _thank you_ to Philipp Hennig for providing the opportunity and infrastructure for this thesis. Without the two of you, I would not have gotten the chance to work on this thesis, which has given me the possibility to learn about a number of amazing topics, including Bayesian inference, efficient linear algebra, jax, physics-informed machine learning, partial differential equations, and gravitational wave simulation. \
  _Thank you_ to Maximilan Dax and Sebastian Wahl for helpful discussions, helping me to learn about the aforementioned topics. \
  A deeply personal _thank you_ to Hannah and Bileam for very fun and engaging, but at the same time thought-provoking and helpful discussions and emotional support. \
  Lastly, a big _thank you_ goes out to Christian Fenton, Patrick Kidger, Felix Köhler, Marvin Pförtner,Thomas Pinder, Daniel Ward, the people at Google DeepMind and all the countless open-source contributors, who will probably not read this, but which I want to thank for writing the software which I have used and built upon. Without them, this work would have been impossible to me in the most literal sense.
  ],
)
#makeTueAIfrontmatter()


#init-acronyms((
  "DE": ("Differential Equation"),
  "PDE": ("Partial Differential Equation"),
  "IC": ("Initial Condition"),
  "SBI": ("Simulation-Based Inference"),
  "GO": ("Gaussian Operator"),
  "PIGO": ("Physics-informed Gaussian Operator"),
  "GP": ("Gaussian Process", "Gaussian Processes"),
  "FNO": ("Fourier Neural Operator"),
  "DKL": ("Deep Kernel Learning"),
  "RMSE": ("Root Mean Square Error"),
  "CRPS": ("Continuously Ranked Probability Score"),
  "BC": ("Boundary Condition"),
  "OOD": ("Out of Distribution"),
  "NR": ("Numerical Relativity", "Numerical Relativities"),
  "GW": ("Gravitational Wave"),
  "ROM": ("Reduced Order Modelling"),
  "RBF": ("Radial Basis Function"),
))

#print-index(title: "List of Acronyms", row-gutter: 6pt)

#v(1fr)
#text([Code Repository], weight: "bold", fill: TUdark, 14pt)

The full implementation and accompanying code for this thesis is available under\
#link("https://github.com/lugin100/Master-Thesis").
#v(1fr)

#pagebreak()
= Introduction
In many scientific fields, especially physics and engineering, researchers are interested in modelling the dynamics of systems to further their understanding of the system at hand @simulation-ubiquity.
Important examples include the study of fluid dynamics @Fluid-dynamics, which informs the development of water- and aircraft, thermodynamics, which is foundational to energy management, and electrodynamics, which governs the design of electronics @DE-book.
Many more examples, such as the modelling of seismic waves, diffusion, chemical reactions, quantum mechanics and robotics can be brought up to underline the importance of the study of dynamical systems @pde-applications.

The prediction of the dynamics of a system from a known initial state is termed the forward problem, and often, mathematical theory can describe the dynamics via differential equations. However, while theory can describe the problem rigorously, and can make statements about the solution (such as existence and uniqueness), it can produce a direct solution to these problems only in very limited, simple cases @uniqueness-theorems-odes @uniqueness-theorem-poisson. Hence, researchers in all of the aformenentioned fields resort to numerical simulation in order to solve differential equations.
While this has been widely successful, it does not transfer directly to inverse problems: These are problems where one seeks the initial conditions or physical parameters that lead to a specific dynamic.
This is arguably even more important (and generally harder) than forward problems @inverse-problems, because researchers are interested in how to build systems such that they behave in a certain way. As an example, an aerodynamicist might simulate the airflow over a particular wing design, but this does not directly answer the question on how to design a wing such that it has certain aerodynamic properties. For this purpose, simulation-based inference has become a popular tool. Here, the inverse problem is seen as a Bayesian inference task, and the inference is learned through a neural network trained on many forward problem solutions @SBI-General @SBI-Application.
This enables researchers to tackle inverse problems directly, but it has the requirement of large amounts of forward problem solutions as training data.
Standard numerical methods can become prohibitively expensive for the solution of many initial conditions or parameter sessions. \
One staggering example is the simulation of gravitational waves emitted by the merger of two black holes. A single forward problem solution through numerical relativity simulation takes on the order of $200.000$ to $1.000.000$ CPU hours, according to #cite(<NR-Cost>, form: "prose").#footnote[While these numbers are outdated due to the source's publication in 2010 and advances in computer hardware & simulation software, the general point on the immense computational cost of NR simulation still stands today.] Building a model to infer parameters like the masses, spins and sky position of the black holes from an observation of the gravitational wave reaching earth, requires on the order of $10^6$ such simulations.
The gravitational wave community has therefore moved to building surrogate models that learn from a limited set of numerical simulations using machine learning @GW-Surrogates-General @GW-Surrogates-General_2. Compared to standard numerical methods, machine learning methods amortize over the training data, delivering fast inference for unseen input.
These surrogate models can be cast into the framework of operator learning @Operator-Learning-Overview: Here, a machine learning model is trained not to learn a function (that is, a mapping from real numbers to real numbers) but instead learn an operator that maps from functions to functions. A trained neural operator can predict the full trajectory of a dynamical system given its initial value function. \
The idea to directly model and learn the mapping from initial conditions to the trajectory is incredibly powerful and has been successfully used for example in weather forecasting using a Fourier neural operator @FourCastNet.

A second field of machine learning has proven useful for the solution of differential equations, namely physics-informed machine learning @PiML-Overview. The goal here is to encode known physical information into the model to improve its performance. This can range from boundary conditions, energy conservation and similar known constraints to the differential equation itself. Incorporating these information can constrain the space of possible solutions, simplifying the probem. At the same time, it leads to more physical results in the sense that they fulfill the constraints they are expected to. \
One machine learning model that is particularly suited to this is the Gaussian process. Here, #cite(<linpde>, form: "prose") have shown that if the physical information can be expressed through a linear functional of the solution, a Gaussian process learning this solution can be conditioned exactly on this information. Through this, Gaussian processes can generalize numerical solvers for linear #acrpl("PDE"). The conditioning can also be used to improve the error and uncertainty of Gaussian process models of the solution of #acrpl("PDE").

The goal of this thesis is to combine the two described frameworks: Operator learning enables amortization over data, while incorporating physics information provides physical grounding similar to numerical methods. \
The natural way to do this is through Gaussian inference, because Gaussian processes can be turned into operators and be conditioned on physical information.

The idea behind turning a Gaussian process into an operator is surprisingly simple, as shown by #cite(<Gaussian-Operator>, form: "prose"):
+ The first idea is to parameterize the input space in some way. This can be for example a discretization of the initial condition, or a parameterization of the differential equation. This means that the operator that needs to be learned does not map from a function space to a function space, but instead from a real vectorspace to a function space.
+ The second idea is to build the Gaussian process on the joint space of the parameters and the domain of the solution function. It then represents a distribution at test parameters and evaluation points.

The Gaussian process can be evaluated in a curried fashion: Given a parameter, it produces a Gaussian process on the solution domain. This is analogous to the probabilistic currying presented by #cite(<prob-currying>, form:"prose"). In this paper, the authors make a connection betwen neural operators and function-valued Gausian processes. The probabilistically curried Gaussian process is an operator that maps a parameter to a Gaussian process on the domain solution. This object is termed #acr("GO").

//This produces an object that can be evaluated for a parameter to produce an object, which in turn can be evaluated at any point of the solution domain, to produce a posterior distribution over the solution corresponding to the input parameter and point.
//This is analogous to the function-valued Gaussian processes presented by #cite(<prob-currying>, form:"prose"). The authors make a connection between these function-valued operators and neural operators.
//This can be seen as a function-valued Gaussian process: A Gaussian process that when evaluated, produces a Gaussian process. has an interpretation of a learned operator, essentially the inverse of what #cite(<prob-currying>, form:"prose") show. \
The problem with this approach is the demand for lots of conditioning data to adequatly cover the data space, which is the cartesian product between the parameter space and the solution domain. Because Gaussian proccesses famously scale cubically in the number of conditioning points #footnote[Assuming matrix multiplication in $cal(O)(n^3)$, which is standard and assumed throughout this work.]
, this quickly becomes prohibitively expensive @GPs-book.
This work leverages one crucial assumption to make inference tractable:
The mean function and kernel of the joint space are assumed to be the product of two mean functions and kernels over the respective smaller spaces of parameters and solution domain. When the conditioning data lies on a grid such that the same input points from the solution domain are included for each parameter in the conditioning set, this means that the Gram matrices needed for the inference computation have a Kronecker structure, which enables efficient inference.

This work implements an inference algorithm that is quadratic in the number of points from each of the input spaces through precomputed Cholesky decompositions of the Kronecker factors, providing amortized inference over the parameter space. It additionally implements functional conditioning to condition on physical information. The combination of efficient Gaussian operators with physics conditioning is termed #acr("PIGO").
In @sec:experiments, the (PI)-GO methodology is applied to multiple example problems, ranging from relatively simple partial differential equations up to the gravitational wave simulation discussed in the motivation.

Results show that the algorithm works on three different partial differential equations, with physics conditioning providing grounding and performance improvements that make the learned operator competitive to Fourier neural operators. On the practically highly relevant gravitational wave surrogate problem, the Gaussian operator enables a promising novel modelling approach.

#pagebreak()
= Background

This chapter presents the existing theory and results which this work builds upon.

== Simulation <sec:simulation>

Many simulation problems can be described by a #acr("DE"). In its most general form, differential equations are equations that relate a function to its derivatives @DE-book @pde-applications. Through this, they encode a physical law that holds for their solution function. The solution function describes the dynamics of a physical quantity that obeys the law.

A simple to understand example for this is the motion of a pendulum under the influence of gravity, which is taken from #cite(<Pendulum-Example>, form: "prose"). The dynamics can be described with a single variable, namely the angle between the  direction of gravity and the string of the pendulum $theta$, as a function of time. The acceleration of the pendulum is related to the gravitational force pulling it to $theta=0$ and the force produced by air resistance. The acceleration is proportional to the second derivative of $theta(t)$, the air resistance depends on the velocity (so the first derivative of $theta$) and the gravitational force depends on $theta$ itself. This relationship is expressed by the #acr("DE") $(d^2 theta) / (d t^2) = c/(m l) (d theta)/(d t) -g/l sin theta$. All possible dynamics $theta (t)$ must satisfy this equation. However, infinitely many solutions satisfy the DE, which is why more constraints are needed to find the solution to one particular system.
In the example, these additional constraints can be given as the initial position and speed of the pendulum: $theta|_(t=0)= theta_0, (d theta)/(d t)|_(t=0) = omega_0$.

The problem of finding the solution that satisfies both the #acr("DE") and an #acr("IC") is the so-called initial value problem. For other DEs, different constraints such as #acrpl("BC") (conditions on the function's value at its domain boundaries) or mixes of #acrpl("IC") and #acrpl("BC"), are of interest.
The process of computing a solution from a given initial and/or boundary condition is termed forward problem. Often, inverse problems are of even greater interest: Computing the conditions that led to the dynamics of a specific system @inverse-problems. In the example's context, this would be finding the #acrpl("IC") $(theta_0, omega_0)$ that led to the observed trajectory $theta(t)$. It can also mean finding parameters of the #acr("DE") (such as the gravitational constant $g$ or the drag coefficient $c$) given the trajectory and #acrpl("IC").

For the purpose of this work, these problems are put into an abstracted mathematical framework:
Let $p$ a vector of parameters from some space of possible parameters $PP$. \
This can encode anything from #acrpl("IC") or #acrpl("BC") to #acr("DE") parameters. Let there also be a domain $XX$ of the solution, often a subset of spacetime. Then $u_p: XX -> RR$ denotes the solution function of the #acr("DE") given parameters $p$. In this notation, the mapping $p mapsto u_p$ realizes the forward problem, and its inverse ($u_p mapsto p$) the inverse problem.

In most cases, mathematical theory can guarantee the existence and uniqueness of the solution of an initial/boundary value problem @uniqueness-theorems-odes @uniqueness-theorem-poisson. This means that the forward problem is a function: Every parameter maps to exactly one solution. However, it can give an analytic expression for the forward function only in very simple cases. Even for the simple pendulum example presented here, no exact analytic expression for the solution as a function of #acrpl("IC") $p = (theta_0, omega_0)$ is known. Most practically relevant problems entail #acrpl("PDE"), meaning equations where the domain of the solution is multidimensional (e.g. a time and multiple space dimensions) and the #acr("DE") involves partial derivatives of the solution. For these, virtually no analytic solutions are known, and must therefore be computed numerically. The numerical solution of (partial) #acrpl("DE") is a broad field of research, and a whole host of classical methods such as finite element, finite volume or spectral methods exist @numerical-pde-methods.

Inverse problems cannot directly be solved via standard numerical solvers. Instead, one promising approach is that of Bayesian inference @Bayesian-Statistics. Here, a posterior probability distribution over the parameters given the solution trajectory is computed. This requires the formulation of a likelihood function which represents the likelihood of seeing a solution given a parameter vector $p$. However, this likelihood is often intractable for general, black-box simulators. #acr("SBI") tackles this to perform Bayesian inference without access to a closed-form likelihood @SBI-General @SBI-Application. #acr("SBI") uses pairs of data $(p, u_p (x))$ in order to learn a surrogate of the likelihood or the posterior directly. This voids the need for a closed-form likelihood, but instead relies on many simulations in order to train a neural network.


== Gaussian Processes

The #acr("GP") is the most fundamental methodological concept to this work. Hence, a concise overview is given here, and a more thorough introduction can be found in the standard book by #cite(<GPs-book>, form: "prose") that this section is based on. \
A #acr("GP") is a stochastic process, i.e. a distribution over functions $u$. It is called a _Gaussian_ process due to its defining property: Given a set of evaluation points ${z_i| i in {1,...,n}}$ on the domain of $u$, the joint distribution of $(u(z_i))_i$ under the #acr("GP") is a multivariate Gaussian distribution.
Let $m(z) := EE[u(z)]$ the function mapping a point $z$ to the mean of $u(z)$ under the distribution of $u$, and similarly, $k(z,z') := CC"ov"[u(z), u(z')]$ the function for the covariance.
Because the Gaussian distribution is completely parameterized by its mean and covariance, the mean and covariance function  completely parameterize any #acr("GP"): $ u(z) ~ cal(G P)(m(z), k(z,z)) $
This mathematical construct draws its practical importance from the fact that it allows Bayesian inference in closed form.
Given a dataset $cal(D) = {(z_i,y_i) | i in {1,...,n}}$ of $n$ observations, the goal is to find a function $u$ that explains the relationship of $z$ and $y$ up to Gaussian noise:
$ forall i: y_i = u(z_i) + epsilon_i, quad epsilon ~ cal(N)(0,Sigma) $<eq:modelassumption>
For Gaussian inference, also a #acr("GP") prior $cal(G P)(m,k)$ is necessary, which describes the initial guess of the function distribution. The prior can be conditioned on the data with the likelihood as described by @eq:modelassumption using Bayes rule. The resulting posterior is again a #acr("GP"), parameterized by the following mean and covariance function:
$ m|_cal(D) (dot) &= m(dot)&& +k(dot,Z)(k(Z,Z) + Sigma)^(-1) (y - m(Z)) \
k|_cal(D) (dot,dot') &= k(dot,dot')&& -k(dot,Z)(k(Z,Z) + Sigma)^(-1) k(Z,dot') $<eq:posterior-update>
These equations produce the posterior mean and covariance of $u|cal(D)$ evaluated at arbitrary points. The notation $k(Z,dot)$ designates the vector of prior kernel evaluations $k(z_i,dot) quad forall i$, and $k(Z,Z)$ the matrix of evaluations $k(z_i, z_j) quad forall i,j$. \
The matrix $k(Z,Z) + Sigma$ is symmetric positive-definite and therefore has a Cholesky decomposition, which when precomputed, allows computation of the posterior mean and covariance in time quadratic in the number of conditioning points.
In practical use for Bayesian regression tasks, it is important to design a prior process that is able to capture the dynamics of the modelled function. For this, a range of kernel functions exist that can be combined by multiplication and addition to form the covariance function of the prior. Common kernels #acr("RBF") and Matérn-Family of kernels
$ k_"RBF" (x,x') &= exp(-(||x-x'||^2)/(2 sigma^2)) \
  k_("Matérn",nu=1/2) (x,x') &= sigma^2 exp(-(||x-x'||)/rho) \
  k_("Matérn",nu=3/2) (x,x') &= sigma^2 (1+(sqrt(3)||x-x'||)/rho) exp(-( sqrt(3)||x-x'||)/rho) \
  k_("Matérn",nu=5/2) (x,x') &= sigma^2 (1+(sqrt(5)||x-x'||)/rho + (5||x-x'||^2)/(3 rho^2))exp(-( sqrt(5)||x-x'||)/rho)
  $
where $rho$ and $sigma$ are hyperparameters that can be tuned to the problem using maximum likelihood in order to find a representative prior.
#footnote([Strictly speaking, the unconditioned #acr("GP") with optimized hyperparameters is not a prior anymore, in the sense that it did see training data. Nevertheless it will still be referred to as a prior throughout this work, since it is the object that is conditioned on data to produce the posterior.])
The kernels differ in their smoothness: Matérn-$1/2$ produces sample paths that are continuous but indifferentiable ($C^0$), the sample paths of Matérn-$1/2$ are once continuously differentiable ($C^1$) and those of Matérn-$5/2$ are twice continuously differentiable ($C^2$). The sample paths of the #acr("RBF") kernel are infinitely smooth ($C^infinity$) @GPs-book.

== Functional Conditioning
<sec:background-functionals>

Especially, but not restricted to, the case of learning the solution function of a differential equation, one might want to condition the #acr("GP") not just on data, but on more abstract physical information. These information can often be described by a functional, that is a function $cal(L)$ mapping the solution function $u$ to a vector $cal(L)[u] in RR^l$. The standard process of conditioning on data is an instance of this: In this case, the functional $cal(L)$ _evaluates_ the function $u$ at data points $x_i$: $cal(L)[u] = (u(x_i))_i$. The usual condition (see @eq:modelassumption) can then be stated in terms of the functional as $ y = cal(L)[u] + epsilon, quad epsilon ~ cal(N)(0,Sigma). $ The posterior update formulas (see @eq:posterior-update)
can also be expressed with the functional by replacing the explicit evaluation at $X$:
$ m(X) &"becomes" cal(L)[m] &&=: m(cal(L)) \
k(dot, X) &"becomes" cal(L)[y mapsto k(dot, y)] &&=: k(dot,cal(L)) \
k(X, dot) &"becomes" cal(L)[x mapsto k(x, dot)] &&=: k(cal(L),dot)\
k(X,X) &"becomes" cal(L)[x mapsto cal(L)[y mapsto k(x,y)]] &&=: k(cal(L),cal(L)) $<eq:functional-matrix-definitions>
The shorthand notation on the right is mathematically very imprecise. For example, $m(cal(L))$ reads as $m$ evaluated at $cal(L)$, whereas it actually means $cal(L)$ evaluated at $m$. It is nevertheless used because it highlights the analogy between conditioning on data and functionals. \
The notation allows to condition just like in @eq:posterior-update, by setting $Z=cal(L)$. The definitions in @eq:functional-matrix-definitions explain how the objects $m(cal(L))$, $k(dot, cal(L))$ etc. are to be interpreted: $m(cal(L))$ means $cal(L)[m]$, which in turn evaluates to $m(X)$ in the case of the functional that just evaluates the function.
//This already gives the flexibility to condition on for example a periodic boundary condition $u(x_"left") = u(x_"right")$: Using $cal(L)[u] = u(x_"left") - u(x_"right")$ and $y=0$, the GP can be conditioned exactly on the information that the solution function shall have equal value at the left and right domain boundaries, without constraining the actual value.
//It turns out that this mechanism works for a much broader class of functionals than those that merely evaluate the function.

The motivation behind this is that the mechanism turns out to work not just for functionals that evaluate the function.
#cite(<linpde>, form: "prose") proof that the conditioning theorem holds exactly for any functional that is bounded and linear. The conditioning is then performed as in @eq:posterior-update, just with the replacements from @eq:functional-matrix-definitions. This enables conditioning on for example integral constraints (which express preserved quantities such as energy) or differential operators (which express constraints on the derivatives of the solution, such as the differential equation itself).
For example, to express that the spatial integral of $u(t,s)$ is $0$ at time $t$, the functional is $cal(L)[u] = integral_SS u(t,s) med d s = 0$. An important limitation of this method is that the functional must be linear in order for the conditioning theorem to hold. \
To condition on a nonlinear PDE, it must be linearized first.


== Fourier Neural Operators

The forward problem mapping $p mapsto u_p$ presented in @sec:simulation maps to a space of functions, not a space of real numbers or vectors of real numbers.
Its domain is also often a discretization of a function, for example the initial condition.
Such a function $cal(G)$ that maps between function spaces is called an operator.
Most machine learning methods learn vector-valued functions, but there exist methods to learn operators using neural networks @Operator-Learning-Overview.
These neural operators generalize neural networks by replacing the individual neural network layers with parameterized operators.
The most popular of these methods is the #acr("FNO") originally introduced by #cite(<FNO-Original>, form: "prose").
It implements the following approximation operator @FNO-1, @FNO-2:
$ cal(Q) compose sigma(cal(W)_L + cal(K)_L) compose ... compose sigma(cal(W)_1 + cal(K)_1) compose cal(P) $
$cal(P)$ is a lifting operator that lifts the input function to a higher-dimensional space, and conversely, $cal(Q)$ is a projection operator that projects down into the output dimension. \
In the intermediate space, $l$ layers of operators are applied to the intermediate function. These consist of a local operator $cal(W)_l$ and a spectral convolution operator $cal(K)_l$. The latter applies a convolution by performing a multiplication in the spectral domain:
$ cal(K)_l = cal(F)^(-1) compose R_l compose cal(F) $
$cal(F)$ denotes the Fourier transform.
The nonlinearities $sigma$ are standard neural network nonlinear functions that are applied point-wise to the input function. \
In practice, it is impossible to represent arbitary functions and the actions of the component operators on them on a computer. Therefore, the input function is discretized, and the #acr("FNO") components act on the discretized functions. The lifting, projection and local operator layers are parameterized as feed-forward neural networks that act on every discrete input point of the input function. Likewise, the nonlinearities are also applied point-wise. \
The Fourier operators $cal(K)_l$ compute the discrete Fourier transform on the input discretization, apply a tensor multiplication $R_l$ and then compute the inverse discrete Fourier transform.
This enables the #acr("FNO") to learn non-local interactions on the function's domain. \
Through the discretization, the input and output of the #acr("FNO") are again vectors, which makes the computations tractable, but the #acr("FNO") interprets the input as samples of the input function. The difference to a standard neural network is that it accepts arbitrary discretizations of the input function and can predict arbitrary discretizations of the output function. The learned mapping is resolution-invariant, meaning that the operator that is applied is invariant under the resolution of the used discretization.
Additionally, the Fourier transform assumes periodicity in the intermediate function representations, which acts as an inductive bias in the #acr("FNO") architecture that makes periodic solutions easier to learn.

#pagebreak()
= Methodology

This chapter first presents the mathematical framework and ideas and then the implementation for combining Gaussian process operators with conditioning on physical information.

== Setup

Let $XX subset.eq RR^(d_S + 1)$ be some space of spatiotemporal coordinates with $d_S$ displacement coordinates and one time coordinate. Let $PP subset.eq RR^(d_P)$ be some parameter space, as introduced in @sec:simulation.
The goal is to model a latent function $u: PP times XX -> RR$ based on finite datapoints and functional information.
Let $u_p: XX -> RR$ denote the function $x mapsto u(p,x)$ for a fixed parameter value $p$. In the interpretation of #acr("DE") operators, this is the solution or trajectory of the #acr("DE") for a given parameter vector $p$.

The latent function is modelled through a Gaussian process:
$ u_p (x) ~ cal(G P)(m((p,x)), thick k((p,x),(p',x')) $<eq:prior>
The prior mean and covariance function are defined as the product of functions on the spaces $PP$ and $XX$ respectively:
$ m((p,x)) &:= m_PP (p) dot m_XX (x) \
k((p,x),(p',x')) &:= k_PP (p,p') dot k_XX (x,x') $<eq:multiplicativity>

The data is given in the form of a set of points from both spaces, $P_"cond" in PP^(n_P_"cond")$ and $X_"cond" in XX^(n_X_"cond")$, and their corresponding function values $y_D in RR^(n_P_"cond" times n_X_"cond")$, where $n_P_"cond"$ and $n_X_"cond"$ are integers. In this setup, $y_D$ contains the true value of the latent function at every combination of inputs from $P_"cond"$ and $X_"cond"$. Allowing for uncertainty, the data condition is
$ "vec"(y_D) = "vec"(u_(P_("cond",i))(X_("cond",j))) + epsilon,quad epsilon ~ cal(N)(0,Sigma) $<eq:data-condition> with a symmetric positive definite covariance matrix $Sigma in RR^(n_P_"cond" n_X_"cond" times n_P_"cond", n_X_"cond")$.

Similarly, there is physical information encoded in a linear functonal $cal(L)$ of the solution $u_p$. Again accounting for possible uncertainty, the condition is
$ y_L = cal(L)[u_p] + epsilon, quad epsilon ~ cal(N)(0, Tau) $<eq:functional-condition>
Here, $y_L in RR^l$ is the (uncertain) true value of the functional evaluated on the solution function, and $Tau in RR^(l times l)$ is a symmetric positive definite covariance matrix.

//This is the central assumption of the model that together with the regular grid of the conditioning data allows the Kronecker structure of the kernel matrices:
//$ K((P_"cond",X_"cond"),(P_"cond",X_"cond")) = K_P (P_"cond",P_"cond") times.o K_X (X_"cond",X_"cond") $
//which allows the efficient inference described in section #inline-note[Which section?]

== Deep Kernel Learning
<sec:dkl>

As is usual in #acr("GP") regression, the prior kernel has hyperparameters $phi$ that need to be fit to the data. This is achieved via maximizing the likelihood of the data under variation of the kernel hyperparameters.
For the purpose of learning a #acr("DE") solution operator, the relationship between the parameter $p$ and the solution function $u_p$ can be very complex. An illustrative example for this is learning the trajectory of a chaotic #acr("DE") from its initial condition: Small changes in $p$ can have large impacts on the form of $u_p$.
In practice, this means that simple, off-the-shelf kernels are unable to capture the complexity of the true function even with optimized hyperparameters. Another problem is that the parameter space can be rather high-dimensional, for example when encoding the intitial function at disretized points in space.

For these reasons, this work uses #acr("DKL"), a technique first described by #cite(<DKL>, form: "prose"). Here, a neural network $f_theta (p)$ with parameters $theta$ transforms the inputs of the parameter kernel:
$ k_PP (p,p') = k_"base" (f(p), f(p')) $
The parameters $theta$ of the neural network are optimized jointly with the kernel hyperparameters $phi$.
While the implementation does not constrain the choice of network architecture, small feed-forward networks are chosen throughout this work for their simplicity and expressivity.


== Posterior Inference
<sec:posterior-inference>

Let $P_"test" in PP^(n_P_"test")$ be the parameters of interest at inference time, and $X_"test" in XX^(n_X_"test")$ be the points at which the function is to be evaluated, with $n_P_"test"$ and $n_X_"test"$ arbitrary integers. \
Define $Z_"test" := (P_"test", X_"test")$ and similarly $Z_"cond" := (P_"cond", X_"cond")$.
The goal is to compute the posterior distribution attained by evaluating the prior Gaussian process (@eq:prior) after conditioning it on the data (@eq:data-condition) and functional information (@eq:functional-condition). As explained in @sec:background-functionals, the functional conditoning can be handled just like standard #acr("GP") regression as long as the involved quantities are calculated accordingly.

The posterior distribution of $u_(P_"test") (X_"test")$ is Gaussian with mean and covariance given by the conditioned prior mean and covariance evaluated at $Z_"test"$:
$ &m|_(cal(D),cal(L)) (Z_"test") \
&=  m(Z_"test") &&+ vec(k(Z_"test", Z_"cond"), k(Z_"test", cal(L)))
underbrace(mat(k(Z_"cond",Z_"cond") + Sigma, k(Z_"cond", cal(L));
k(cal(L), Z_"cond"), k(cal(L),cal(L)) + Tau;),G)^(-1)
vec(y_D - m(Z_"cond"), y_L - m(cal(L))) \
&k|_(cal(D),cal(L)) (Z_"test",Z_"test") \
&= k(Z_"test",Z_"test") &&- vec(k(Z_"test", Z_"cond"), k(Z_"test", cal(L)))
underbrace(mat(k(Z_"cond",Z_"cond") + Sigma , k(Z_"cond", cal(L));
k(cal(L), Z_"cond"), k(cal(L), cal(L)) + Tau),G)^(-1)
 vec(k(Z_"cond",Z_"test"), k(cal(L), Z_"test"))
$<eq:posterior-block-update>
This hides one important subtlety: $cal(L)$ is a functional acting on a single solution function $u_p$, so it can act on $m_XX$ and $k_XX$, not on $m$ and $p$ directly (recall @eq:multiplicativity). This stems from the assumption that the functional condition holds for all $u_p$, independent from the parameters. Conditioning the functional information at $P_"test"$ resolves this: Defining
$ k(cal(L),cal(L)) := k_PP (P_"test", P_"test") times.o k_XX (cal(L),cal(L)) $<eq:functional-matrix-split>
(and similarly for all the other kernel and mean evaluations involving $cal(L)$) means that the condition is enforced at exactly the parameters of interest.

The computationally most expensive part for computing @eq:posterior-block-update is the inverse of the $(n_(P_"cond") n_(X_"cond") + l) times (n_(P_"cond") n_(X_"cond") + l)$ Gram matrix $G$. The block Cholesky decomposition
$ G =: C C^T, quad C = mat(C_(11), 0; C_(21), C_(22)) $ helps here. Using it, @eq:posterior-block-update becomes
$ &m|_(cal(D),cal(L)) (Z_"test") =  m(Z_"test") &&+ (vec(k(Z_"test", Z_"cond"), k(Z_"test", cal(L))) C^(-1))
(C^(-T) vec(y_D - m(Z_"cond"), y_L - m(Z_"cond"))) \
&k|_(cal(D),cal(L)) (Z_"test",Z_"test") = k(Z_"test",Z_"test") &&- (vec(k(Z_"test", Z_"cond"), k(Z_"test", cal(L))) C^(-1))
(vec(k(Z_"test", Z_"cond"), k(Z_"test", cal(L))) C^(-1))^T. $<eq:posterior-block-cholesky-update>
The computation of $vec(k(Z_"test", Z_"cond"), k(Z_"test", cal(L))) C^(-1)$ and $C^(-T) vec(y_D - m(Z_"cond"), y_L - m(Z_"cond"))$ can use the block structure of the Cholesky matrix such that only inverses of the individual blocks are needed, and $C_(11)$ and $C_(22)$ are triangular. This leaves the question how to compute the Cholesky blocks
$ mat(C_(11), 0; C_(21), C_(22)) mat(C_(11), 0; C_(21), C_(22))^T = G . $
Comparing the blocks and solving for $C_(11), C_(21)$ and $C_(22)$ yields:
$ C_(11) &= "Cholesky"(k(Z_"cond",Z_"cond") + Sigma) \
  C_(21) &= (C_(11)^(-1)k(Z_"cond", cal(L)))^T \
  C_(22) &= "Cholesky"(k(cal(L),cal(L)) + Tau - C_(21)C_(21)^T)
$
Note that $C_(22)$ is the Cholesky factor of the Schur complement $G\/(k(Z_"cond",Z_"cond") + Sigma)$. \
This derivation gives a direct recipe on how to compute the posterior: Given all the necessary Gram matrices, first, compute the Cholesky factors, and then, compute $vec(k(Z_"test", Z_"cond"), k(Z_"test", cal(L))) C^(-1)$ and $C^(-T) vec(y_D - m(Z_"cond"), y_L - m(Z_"cond"))$ via the blocks. These are the constituents of the posterior mean and covariance update (@eq:posterior-block-cholesky-update).

It is possible to precompute $C_(11)$ in the data conditioning step, because it does not depend on $Z_"test"$ and $cal(L)$. This makes it possible to amortize the conditioning over many inference calls even with different functional conditionings.

The Cholesky decomposition for $C_(11)$ naively costs $cal(O)(n_(P_"cond")^3 n_(X_"cond")^3)$, which is very expensive when the conditioning dataset is large.
Here, the central assumption of @eq:multiplicativity comes in. \
Because the mean and kernel are the product of the means and kernels on the subspaces $PP$ and $XX$ and the data contains every combination of points from these spaces, the mean vectors and kernel matrices split into Kronecker products:
$ m(Z) &= m((P,X)) &&= m_PP (P) times.o m_XX (X) \
  k(Z,Z) &= k((P,X),(P,X)) &&= k_PP (P,P) times.o k_XX (X,X) $
This is very helpful especially for the kernel matrices. Defining an object that represents a Kronecker product between two matrices makes it possible to have a representation of for example $k(Z_"test", Z_"cond") = k_PP (P_"test", P_"cond") times.o k_XX (X_"test", X_"cond")$ that evaluates the Kronecker product lazily. Some computations necessary for the inference can then be sped up by exploiting the Kronecker structure. For example, $C_(21) = (C_(11)^(-1)k(Z_"cond", cal(L)))^T = (C_(11)^(-1) (k_PP (P_"cond", P_"test") times.o k_XX (X_"cond", cal(L)))^T$ can be cheaply computed via inverses of the much smaller Kronecker factors if $C_(11)$ also has Kronecker structure.

In general, this is not the case. Recall that $C_(11)$ is defined as $"Cholesky"(k(Z_"cond",Z_"cond") + Sigma)$. $k(Z_"cond",Z_"cond")$ has Kronecker structure, and the Cholesky decomposition of a Kronecker product is the Kronecker product of the Cholesky factors of the Kronecker factors. However, the sum $k(Z_"cond",Z_"cond") + Sigma$ destroys the Kronecker structure, even if $Sigma$ were Kronecker-structured. Therefore, from now on, $Sigma$ is assumed to be zero. \
This means that the data observations are assumed as exactly correct, without variance.
On the other side, it means that $C_(11)$ is the Kronecker product of the Cholesky factors of $k_PP (P_"cond", P_"cond")$ and $k_XX (X_"cond", X_"cond")$. This turns the aforementioned cost of $cal(O)(n_(P_"cond")^3 n_(X_"cond")^3)$ into $cal(O)(n_(P_"cond")^3 + n_(X_"cond")^3)$, and it allows efficient calculation of $C_(21)$. Because $C_(21)$ then also inherits the Kronecker structure, the expression $C_(21) C_(21)^T$ needed for $C_22$ is also cheaper.

For $C_(22) = "Cholesky"(k(cal(L),cal(L)) + Tau - C_(21)C_(21)^T)$, the Kronecker structure breaks just like for $k(Z_"cond",Z_"cond") + Sigma$ due to the summation. In practice, this does not matter however. If it had Kronecker structure, one of its factors would be a $n_(P_"test") times n_(P_"test")$-matrix, which is often $1 times 1$ in practice. In this case, there is nothing to be gained in comparison to the Cholesky decomposition on the dense Schur complement. The reason why $n_P_"test"$ is often $1$ is discussed in @sec:inference.

== Implementation

This section describes the implementation of the #acr("PIGO") algorithm. It is structured as follows:
First, the implementation of a ``` KroneckerLinearOperator``` based on ``` lineax``` (@lineax) is presented. This enables the efficient computations described in the previous section. \
The following subsections describe the implementation via its interface in the sequence a practioner would use it to model an operator. \
The implementation is built upon the ``` GPJax``` package by #cite(<gpjax>, form: "prose") for Gaussian processes.
It reuses and extends the functionality for model definition and training, and  adds the functionality for conditioning on functionals #footnote[This functionality is already implemented in ``` linpde-gp``` (@linpde), but the decision was made to reimplement it for didactic puposes.] while keeping the usage workflow very close to the original application programming interface of ``` GPJax```.

=== Kronecker Linear Operators

As explained, the tractability of the #acr("GP") inference mechanism heavily relies on the Kronecker structure of the involved kernel evaluation matrices.
When a matrix has a decomposition into Kronecker factors, common operations such as the matrix-vector product can be implemented much more efficiently.
This is a well-known fact; see #cite(<Kronecker-LA>, form: "prose") for a reference of the properties used in this chapter and an argument for the ubiquity of Kronecker structured matrix linear algebra.
This functionality is implemented in the form of a ``` KroneckerLinearOperator``` class extending the lineax package @lineax for this work.

The class encapsulates a linear operator that is defined as the Kronecker product of two other linear operators. It never instantiates the full matrix unless ``` as_matrix()``` is explicitly called.
The notation $A$ and $B$ is used for the Kronecker factors in this subsection to highlight the generality of the implementation. They correspond to Gram matrices on the spaces $PP$ and $XX$ in the notation used throughout this work.
While storing the full matrix $A times.o B$ for two matrices of shape $(n_A, m_A)$ and $(n_B,m_B)$ respectively would take $cal(O)(n_A n_B m_A m_B)$ space, the ``` KroneckerLinearOperator``` only takes the space required for storing the constituent linear operators, which is $cal(O)(n_A m_A  + n_B m_B)$ in the case of dense matrix operators. If the constituents again have special structure such as diagonality or Kronecker structure, the memory footprint is further reduced. For computations, the class implements the matrix-vector product via the vec-trick:
$ (A times.o B)v = "vec"(B "mat"(v) A^T) $<vec-trick>
Here, $"mat"(v)$ denotes the $(m_A times m_B)$-matrix produced from reordering the vector $v$ of length $m_A m_B$ row-wise, and $"vec"$ denotes its inverse, flattening the matrix back to a vector. \
Using the vec-trick, the matrix-vector product takes $cal(O)(n_A m_A + n_B m_B)$ multiplications instead of the naive $n_A m_A n_B m_B$. For matrix multiplication, the implementation `vmap`s over the matrix-vector product in the general case. In the special case that the other factor is also a ``` KroneckerLinearOperator```, the multiplication is performed using the mixed-product property:
$ (A times.o B)(C times.o D) = (A C) times.o (B D) $<mixed-product>
which again saves computation by operating exclusively on the smaller constituent operators.

In the inference mechanism, matrix multiplication with the inverse of the Kronecker-structured Gram matrix is needed.
Because matrix inversion propagates to the Kronecker factors ($(A times.o B)^(-1) = A^(-1) times.o B^(-1)$), this is in theory easy to implement: The inverse of a ``` KroneckerLinearOperator``` is another ``` KroneckerLinearOperator``` with inverted factors, and all the previous efficient implementations  are directly available. Though, in practice, one wants to avoid explicit construction of the matrix inverses for numerical stability. Hence, following the ``` lineax``` architecture, a solver class is implemented that handles linear solves with the ``` KroneckerLinearOperator```. Using the rules from above (@vec-trick and @mixed-product), it dispatches the computation to linear solves on the factor operators. This also realizes efficiency gains from exploiting potential structure of the factors (such as triangularity). \
Lastly, the inference mechanism needs to compute the square of a Kronecker-structured matrix as the covariance update. If the user requests only the posterior variance instead of the full covariance, only the diagonal of this product is required. Here, the Kronecker structure once again admits a simplification:
$ diag((A times.o B)^T (A times.o B)) = diag(A^T A) times.o diag(B^T B) $
This follows from @mixed-product and because the diagonal of Kronecker products is the Kronecker product of the diagonals. The expressions $diag(A^T A)$ can be efficiently computed by summing over the element-wise squares of the matrix columns. These tricks combined allow the computation in $cal(O)(n_A m_A + n_B m_B + m_A m_B)$ compared to the naive $cal(O)(n_A^2 n_B^2 m_A m_B)$. This already includes the instantiation of the dense (but still diagonal) result, which the ``` KroneckerLinearOperator``` does not perform eagerly but the inference mechanism must eventually do to obtain the final result.


 @tab:kronecker-operations sums up the implementation of the discussed operations.


#figure(
table(
  columns: (auto, auto, auto),
  inset: 10pt,
  align: horizon,
  table.header(
    [*Operation*], [*Algebraic Trick*], [*Implementation*],
  ),
  $(A times.o B)^T$, $=A^T times.o B^T$, [Return new ``` KroneckerLinearOperator``` with transposed factors.],
  $(A times.o B)v$, $="vec"(B "mat"(v) A^T)$, [Matrix multiplication with factors],
  $(A times.o B)(C times.o D)$, $=(A C) times.o (B D)$, [Matrix multiplication of factors],
  $(A times.o B)^(-1) v$, $="vec"(B^(-1) "mat"(v) A^(-T))$, [Linear solves with factors],
  $(A times.o B)^(-1)(C times.o D)$, $=(A^(-1) C) times.o (B^(-1) D)$, [Linear solves with factors],
  $"diag"((A times.o B)^T (A times.o B))$, $(sum_i A_(i j)^2)_j times.o (sum_k B_(k l)^2)_l$, [Squared sum on factors]
), caption: "Overview of operations involving Kronecker products, the exploited algebraic trick and their efficient implementation."
)<tab:kronecker-operations>

=== Prior Definition
<sec:prior-definition>

The first modelling step is to define two independent priors on the spaces $PP$ and $XX$. This can be done through the existing ``` GPJax``` implementation, with three additions:
- A ``` DeepKernelFunction``` object is implemented following #cite(<DKL-impl>, form: "prose") to facilitate #acr("DKL") as explained in @sec:dkl.
- The implementation of the Matérn family of kernels is changed for the following reason: The sample paths of Matérn-$nu$ are in $C^(2(nu - 1/2))$. This is practically relevant because the functional condition might differentiate its input function, which is applied twice to the kernel to compute $k(cal(L), cal(L))$. For example, when conditioning on a second order PDE, $k(cal(L), cal(L))$ relies on the fourth derivative of the kernel. Only Matérn-$5/2$ is theoretically equipped to handle this. Even then, the standard GPJax implementation fails, because the fourth-order autodifferentiation of the kernel fails numerically, producing NaNs. To prevent this, the implementation of the Matérn kernels is changed to resort to its $2(nu - 1/2)$-order Taylor expansion when $x approx x'$, which guarantees sufficient stable differentiation, because autodiff has to differentiate a simple polynomial. Higher Taylor orders are unnecessary because they vanish for the use case $x=x'$. This is a failure case that even ``` linpde-gp``` does not properly remedy. The analytic derivatives are not implemented for multidimensional Matérn-kernels, and the implementation resorts to the unstable autodiff.

- A ``` SeparablePrior``` object is exposed that combines two priors on separate domains to represent the prior on the joint domain $PP times XX$.

Typical usage would then look as follows:
```Python
import gpjax as gpx

meanf_P = gpx.mean_functions.zero_mean()
kernel_P = gpx.kernels.Matern32()
prior_P = gpx.gps.Prior(meanf_P, kernel_P)

meanf_X = gpx.mean_functions.zero_mean()
base_kernel_X = gpx.kernels.Matern52()
network = ... # Some callable Equinox module
kernel_X = gpx.kernels.DeepKernelFunction(base_kernel_X, network)
prior_X = gpx.gps.Prior(meanf_X, kernel_X)

prior = separable_gps.SeparablePrior(prior_P, prior_X)
```

=== Training

For the Gaussian likelihood, the dense mean vector and Gram matrix of the training data are required, meaning that the Kronecker structure cannot be exploited here.
Together with the fact that training a deep neural network with a possibly high-dimensional input space requires a large dataset, this means that optimization must use mini-batches.
Most of the implementation for training reuses the machinery for optimizers, autodifferentation and parameter wrapping provided by ``` equinox```, ``` gpjax```, ``` paramax``` and ``` optax``` @equinox @gpjax @paramax @optax. It is extended with a custom training loop that includes intermittent validation loops, logging through CoreWeave (formerly: Weights & Biases) @wandb and early stopping. Continuing the usage example, this is what the training could look like:

```Python
P_train = ... # some array of shape (n_P_train, d_P)
X_train = ... # some array of shape (n_X_train, d_S+1)
y_train = ... # some array of shape (n_P_train, n_X_train)
D_train = gpx.SeparableDataset(P_train, X_train, y_train.ravel())
likelihood = gpx.likelihoods.Gaussian(num_datapoints=D_train.n, obs_stddev=0.001)
model = prior * likelihood
loss = -gpx.objectives.separable_conjugate_mll(model, D_train)
import optax
optimzer = optax.adamw(# some fixed or scheduled learning rate #)
fit_model, losses = gpx.fit(
    model=model,
    objective=loss,
    train_data=D_train,
    optim=optimizer,
    num_iters=..., # number of steps
    batch_size=..., # batch size
    key=..., # jnp.random.key
)
```

Validation, logging and early stopping are omitted here for brevity.

=== Conditioning

The prior can be conditioned on data and functionals as described in @sec:posterior-inference.
The implementation provides a method ``` condition_on_data``` that computes the kernel matrices $k_PP (P_"cond", P_"cond")$ and $k_XX (X_"cond", X_"cond")$, then computes the Cholesky decompositions of those matrices, and uses these to construct a ``` KroneckerLinearOperator``` that represents $C_11$.
It also computes the data residual $y_D - m(P_"cond") times.o m(X_"cond").$ These are all the quantities that do not depend on the test set and functionals and as such can be computed eagerly for amortization.

The method ``` condition_on_functional``` requires a functional $cal(L)$ and corresponding data $y_L$, and optionally accepts a scalar uncertainty.
It does not compute anything eagerly, and instead just saves the given data. This makes it possible to call ``` condition_on_functional``` multiple times to condition on multiple different functionals. Two functionals $cal(L)_1, cal(L)_2$ are combined to the functional $cal(L): u mapsto vec(cal(L)_1 [u], cal(L)_2 [u])$, and the $y_L$-data and variance are similarly stacked. When computing $k(cal(L),cal(L))$ at inference time, this gives the full functional Gram matrix $mat(k(cal(L)_1, cal(L)_1), k(cal(L)_1, cal(L)_2); k(cal(L)_2, cal(L)_1), k(cal(L)_2, cal(L)_2))$. In comparison to eagerly computing $k(cal(L)_1, cal(L)_1)$ and $k(cal(L)_2, cal(L)_2)$, this procedure retains the cross-covariance between the functional's information. Multiple calls stack the data recursively such that this works for an arbitrary number of different functionals.

The computation of $k_XX (cal(L),cal(L)) = cal(L)[x mapsto cal(L)[x' mapsto k_XX (x,x')]]$ is not straightforward. $cal(L)[x' mapsto k_XX (x,x')]$ is a vector of length $l$, so $x mapsto cal(L)[x' mapsto k_XX (x,x')]$ is a vector-valued function, but the functional $L$ is defined on real-valued functions. The notation $cal(L)[x mapsto cal(L)[x' mapsto k_XX (x,x')]]$ means that $cal(L)$ applies to every component function of the vector-valued function individually, finally producing an $l times l$-matrix. This can be slow because the outer functional is applied to every index of the output of the inner functional, essentially building the matrix entry by entry. To circumvent this, the user can optionally define the functional to act on vector-valued functions and apply the desired operation on every component function in a vectorized manner. In practice, this means considering an extra batch dimension and replacing any ``` jnp.grad``` with ``` jnp.jac```. When passing ``` vectorize=True``` in the call to ``` condition_on_functional```, the implementation exploits this to compute $k_XX (cal(L),cal(L))$ directly via $cal(L)[x mapsto cal(L)[x' mapsto k_XX (x,x')]]$ without having to ``` vmap```. The functional is then evaluated exactly $2$ times compared to $2l$ times in the element-wise case. This often improves the time to compute $k_XX (cal(L),cal(L))$, but a quantitative analysis has not been performed.

To continue the example, here, the trained model is conditioned on a dataset and two functionals. One of them contains gradients of the solution function, one numerically integrates it.
```Python
P_cond = ... # some array of shape (n_P_cond, d_P)
X_cond = ... # some array of shape (n_X_cond, d_S+1)
y_cond = ... # some array of shape (n_P_cond, n_X_cond)
D_cond = gpx.SeparableDataset(P_cond, X_cond, y_cond.ravel())
posterior = fit_model.condition_on_data(D_cond)

# Solution is differentiable at the boundary:
# ∂u/∂s(X_left) - ∂u/∂s(X_right) = 0
T = ... # array of time points at which to condition
S_left = ... # Left domain boundary
S_right = ... # Right domain boundary
X_left = gpx.cartesian_concatenation(T, S_left)
X_right = gpx.cartesian_concatenation(T, S_right)

def L_smooth(u):
    grad = jax.grad(u)

    def diff(x_left, x_right):
        return grad(x_left)[1] - grad(x_right)[1]

    return jax.vmap(diff)(X_left, X_right)

y_smooth = jnp.zeros_like(T)
cond_posterior.condition_on_functional(L_smooth, y_smooth)

# Integral over space is 0 at times T
S_integration = ... # integration points in space
integration_points = gpx.cartesian_concatenation(T, S_integration)

def spatial_integral(u):
    values = jax.vmap(u)(integration_points)
    values = values.reshape(len(T), len(S_integration))
    return jax.scipy.integrate.trapezoid(values, S_integration, axis=-1)

y_integral = jnp.zeros_like(T)
cond_posterior.condition_on_functional(spatial_integral, y_integral)
```
=== Inference
<sec:inference>

For inference, the user passes $P_"test"$ and $X_"test"$ at which the posterior is sought. \
The implementation first computes all the required kernel evaluation matrices and combines them to ``` KroneckerLinearOperators```. $k_XX (cal(L),cal(L))$, $k_XX (cal(L), X_"cond")$ and $X_"test" mapsto k_XX (cal(L), X_"test")$ are cached to be optionally reused in future inference invocations with the same functionals. \
In practice this means that the expensive $k_XX (cal(L),cal(L))$-matrix, while not being precomputed during the functional conditioning, it is still computed just once at the first batch during batched inference. The rest of the implementation follows precisely the maths described in @sec:posterior-inference, implemented with the ``` KroneckerLinearOperators``` and block matrix computations.
The method can optionally produce the full covariance or just the diagonal variance, in which case the efficient ``` KroneckerLinearOperator.squared_sum()``` method is used.

```Python
P_test = ... # some array of shape (n_P_test, d_P)
X_test = ... # some array of shape (n_X_test, d_S+1)
posterior_dist = cond_posterior.predict(
    P_test, X_test, return_covariance_type="diagonal"
)

posterior_mean = posterior_dist.mean.reshape((n_P_test, n_X_test))
posterior_std = jnp.sqrt(posterior_dist.variance).reshape((n_P_test, n_X_test))
```

This interface accepts test points with arbitrary $n_P_"test"$. The solution on $XX$ is conditioned on the functional information at all points from $P_"test"$ in accordance with @eq:functional-matrix-split. \
Thus, all test points contain the conditioning information from the functional at all test parameters. This is not inherently bad, but often unwanted because conditioning the inference at a single $p_"test"$ on the functional holding at that particular $p_"test"$ delivers the most information with the least computational effort. Therefore, a second, simplified interface is offered:
Calling the posterior with a single $p_"test"$ yields a function that can be evaluated at $X_"test"$. This interface implements the probabilistic currying introduced by #cite(<prob-currying>, form:"prose"): The conditioned GP can be seen as a function-valued GP, because it can be evaluated at a point in $PP$ to produce a GP over points in $XX$.

#pagebreak()
= Experiments
<sec:experiments>

This section presents the application of #acr("PIGO") to multiple example problems.
In all of them, the choice of optimization algorithm is ``` Adamw``` @adamw and the neural network for #acr("DKL") is a fully connected network with sigmoid activation; implemented in equinox @equinox.

The experiments have been performed in a sequential fashion, and not all figures can be reproduced from the final repository state to keep it small. To assure reproducibility, all figures contain a link to the repository state (commit) that generated the plot.

The experiments in @sec:Burgers, @sec:Wave and @sec:Navier use ``` exponax```, a numerical PDE solver by #cite(<exponax>, form: "prose"), to generate the datasets. ``` Exponax``` uses dimensionless units, which is adopted throughout these chapters.

== Burgers Equation
<sec:Burgers>

This example concerns Burgers Equation, a nonlinear #acr("PDE"), in one spatial dimension @exponax:

$ (partial u)/(partial t) + 1/2 (partial u^2)/(partial s) = nu (partial^2 u)/(partial s^2) $<eq:Burgers>

It is fundamental to applications in fluid mechanics, nonlinear acoustics and traffic flow. However, for this example, no specific application is chosen. Instead, it is considered on $T in [0, 5]$, $S in [0, 5]$, with the diffusion coefficient $nu = 1$ and periodic #acrpl("BC"). \
The Gaussian operator shall learn the mapping from an initial condition $u(t=0,s)$ to the full trajectory $u(t,s)$. \
The #acrpl("IC") are drawn from a distribution of two sines with fixed frequency and random amplitude and phase. @fig:burgers-ICs shows 20 #acrpl("IC") drawn from this distribution.
#figure(
  image("Figures/Burgers/Data/IC-Samples.pdf", width: 100%),
  caption: [#text(fill: TUdark)[20 Samples] drawn from the distribution of initial conditions. #hash-link("bf0dd5bc")],
) <fig:burgers-ICs>


#figure(
  image("Figures/Burgers/Data/Exemplary-Trajectory.pdf", width: 100%),
  caption: [An exemplary #text(fill: TUdark)[ground truth trajectory] following Burgers equation. #hash-link("bf0dd5bc")],
) <fig:burgers-ground-truth>

@fig:burgers-ground-truth shows one exemplary ground truth trajectory generated with ``` exponax```. The dynamics are stronger in the first half of the observed timeframe and slower in the second half. \
In particular, at the beginning, the solution forms a shockwave with increasing steepness which is due to the nonlinear element of the PDE. Both of these phenomena are typical for all trajectories, not just this example. However, the intensity of the shockwave and its location in space varies across samples.
For the training, validation and conditioning datasets, the solutions are discretized to $14$ points in time and $20$ points in space. This yields $n_X_"train" = 280$. The #acr("IC") is discretized on $n_P_"train" = 80$ points.

=== Model
<sec:Burgers-Model>

The PDE is of order $2$, so a Matérn kernel modelling it's solution must have $nu >= 5\/2$ in order to be able to condition on the PDE, as discussed in @sec:prior-definition. The natural choice is $nu = 5\/2$, because it makes no further assumptions on the solution's regularity. Hence, this kernel is chosen for $k_XX$. For $k_PP$, a deep kernel is utilized: The $80$ #acr("IC") points are mapped through a fully connected deep neural network with hidden layers $[64, 32]$ down to a dimension of $8$, which is fed into a Matérn-$3\/2$ base kernel. In total, the model has $7444$ trainable parameters. Training used a dataset of $5000$ samples with a batch size of $64$. \
The hidden dimensionality and learning rate schedule underwent some manual optimization on a validation test set of size $128$. The final learning rate schedule uses $40$ warmup steps ($approx 1\/2$ epoch) to ramp up to a maximum of $0.2$, before decaying to half of the maximum at step $400$ using cosine decay. Before reaching this, the optimization stopped after $230$ steps due to early stopping on the validation set.

The trained model is subsequently conditioned on data with $n_P_"cond"=512$ samples. \
This trained and conditioned model produces the trajectory shown in @fig:burgers-prediction on the same sample from @fig:burgers-ground-truth, which the model has not seen during training, validation or conditioning.
The posterior mean is visually close to the ground truth. The largest deviations occur close to $t=0$ and around the shockwave, which makes sense, because these are the points in time and space where the trajectory is most dynamic. The posterior standard deviation is quite large given the mean's accuracy, meaning that the prediction is underconfident.
#figure(
  image("Figures/Burgers/No-Functional/Exemplary-Trajectory.pdf", width: 100%),
  caption: [#text(fill: TUdark)[The trajectory from @fig:burgers-ground-truth] and the #text(fill: TUred)[posterior mean and standard deviation]. Prediction has good visual agreement with notable differences in areas of large change. #hash-link("0b3ed35a")],
) <fig:burgers-prediction>
To quantify these observations, the model is evaluated on an independent test set of $n_P_"test"=100$ samples.
@fig:RMSE shows the #acr("RMSE") between the predictions mean and the ground truth on the test data set. The left plot shows the performance across the $100$ samples. It's distribution is skewed towards small values, with two outliers that have a larger RMSE. The overall RMSE is $0.046$. The RMSE as a function of time is larger in the beginning and smaller at the end. This is somewhat counterintuitive since the model is given the solution at $t=0$, but it makes sense considering that the solutions are much more dynamic in the beginning. The RMSE across space shows smaller errors at the domain boundaries, which is probably due to the periodic #acr("BC").
#figure(
  image("Figures/Burgers/No-Functional/RMSE.pdf", width: 100%),
  caption: [#acr("RMSE") between predictions and ground truth across samples (left), time (upper right) and space (lower right). #acrpl("RMSE") are smaller at later times and at the domain boundaries. #acr("RMSE") distribution across samples is skewed towards lower values. #hash-link("0b3ed35a")],
) <fig:RMSE>

@fig:calibration shows the calibration curve of the model, which plots the empirical deviation of the prediction from the predicted confidence.
The curve confirms the underconfidence of the model already suspected from @fig:burgers-prediction.
#figure(
  image("Figures/Burgers/No-Functional/Calibration.pdf", width: 100%),
  caption: [Empirical coverage versus predicted confidence of model predictions. Model is underconfident. \ #hash-link("0b3ed35a")],
) <fig:calibration>

@fig:difficulty plots the actual RMSE for each sample on the y-axis against the RMSE of the IC to its closest IC from the training data. The latter serves as a measure for the difficulty of the sample. The scatterplot shows a positive correlation, meaning that the model performs better on simpler samples, with only few outliers. Also, most samples lie below the diagonal, which means that the model has learned to interpolate the parameter space.
All of these measures combined are good indicators that the trained model has learned the P#acr("DE") operator well; \
and certainly better than its confidence suggests.

#figure(
  image("Figures/Burgers/No-Functional/Difficulty.pdf", width: 100%),
  caption: [Difficulty versus model's performance for each sample. Model performs better on simpler samples. \ #hash-link("0b3ed35a")],
) <fig:difficulty>


=== Functional Conditioning Results

The model is now additionally conditioned on functional information. The first considered physical information encodes the periodic boundary condition, meaning that the values and spatial derivatives of the solution at the domain boundaries agree:
$ cal(L)_"BC" [u] = vec(u(t, s=0) - u(t, s=5), (partial u)/(partial s) (t, s=0) - (partial u)/(partial s) (t, s=5)) = 0 quad forall t. $
This condition is enforced at $200$ time points. \
The next functional encodes the fact that the spatial integral is conserved across time for all solutions. The initial conditions all integrate to $0$, so this is the value all spatial integrals must fulfill across time and samples:
$ cal(L)_"INT" [u] = integral_0^5 u(t,s) "ds" = 0 quad forall t $
This functional is implemented via numerical integration at $200$ points in space, and enforced at $100$ points in time. The conditioning uncertainty is $tau = 0$ because they hold exactly. \
For inference on the test set, the functionals are only computed once and cached, because the constraints do not depend on the samples. @fig:RMSE-Sequential, @fig:calibration-Sequential and @tab:sequential-statistics show the evaluation of the conditioned models ($u|D,"BC"$, $u|D,"INT"$ and $u|D,"BC","INT"$) in comparison with the model only conditioned on data ($u|D$).

#figure(
  image("Figures/Burgers/Sequential/RMSE.pdf", width: 100%),
  caption: [RMSE between predictions and ground truth for different functional conditionings. #text(fill: TUred)[BC] improves results slightly and #text(fill: TUgold)[INT] significantly compared to #text(fill: TUdark)[baseline]. #text(fill: TUblue)[Model with both conditions] performs best. #hash-link("5e086406")],
) <fig:RMSE-Sequential>

#figure(
  image("Figures/Burgers/Sequential/Calibration.pdf", width: 100%),
  caption: [Calibration of predictions. Physics conditioning improves calibration slightly. #text(fill: TUblue)[Model with both conditions] performs best. #hash-link("5e086406")],
) <fig:calibration-Sequential>

#figure(
table(
  columns: (auto, auto, auto, auto, auto, auto),
  inset: 4pt,
  align: horizon,
  table.header(
    [*Model*], [*Total\ RMSE*], [*CRPS*], [*Spatial integral RMSE*], [*BC discontinuity RMSE*], [*BC indifferentiability RMSE*]
  ),
  text(fill: TUdark)[$u|D$], $0.046$, $0.025$, $0.162$, $0.034$, $0.010$,
  text(fill: TUred)[$u|D,"BC"$], $0.042$, $0.024$, $0.135$, $0.034$, $0.011$,
  text(fill: TUgold)[$u|D,"INT"$], $0.029$, $0.017$, $0.020$, $0.068$, $0.032$,
  text(fill: TUblue)[$u|D,"BC","INT"$], $0.030$, $0.015$, $0.018$, $0.034$, $0.011$,
  ),
  caption: [Summary statistics of the evaluated models. The last three columns measure the RMSE between the value of the respective functional and expected value. #text(fill: TUblue)[$u|D,"BC","INT"$] strongly improves integral error, while keeping #acr("BC") errors low, which #text(fill: TUgold)[$u|D,"INT"$] does not.  #hash-link("5e086406")]
) <tab:sequential-statistics>

It is evident that the incorporation of physical information, especially that from the integral constraint, improves the accuracy of the predictions.
The RMSE of $u|D,"BC","INT"$ is $35%$ lower than that of $u|D$.
The boundary condition alone does not make as much of a difference for the accuracy. This is probably because the information only regards two locations of the solution and not the whole domain. Interestingly, the region where the boundary condition improves the RMSE is not close to $t=0$ and $t=5$, but in the middle of the domain. \
The reason could be that the model has learned the boundary condition already from the data, and that the remaining RMSE is too small to see an effect from further conditioning. This is reasonable because the RMSE of $u|D$ is much smaller at the boundaries than in the middle of the domain. Also, the model $u|D,"INT"$ has a large error at $s=5$, which the boundary condition does remedy. $u|D,"BC","INT"$ is therefore the most physically consistent of the models: It reduces the integral error by almost an order of magnitude from the baseline, while preserving the #acr("BC") error that $u|D,"INT"$ alone does not preserve. \
It also does not lose calibration compared to the baseline $u|D$ which is not true for the models conditioned on just one of the functionals, although this effect is small and the model is still very underconfident.
The Continuously Ranked Probability Score (CRPS, @CRPS) #acused("CRPS") measures a model's accuracy and calibration, and here, $u|D,"BC","INT"$ performs best.

The model cannot be conditioned directly on the #acr("PDE"), because it is nonlinear. It is possible to nevertheless do so approximately by linearizing it first. The linearization is performed around a reference solution $m$ with perturbation $v = u - m$.
Substituting $u = m + v$ into Burger's equation yields
$ underbrace(dvp(m,t) + m dvp(m,s) - nu dvp(m,s, deg: 2), =0) + dvp(v,t) + m dvp(v,s) + v dvp(m,s) + underbrace(v dvp(v,s), approx 0) = nu dvp(v,s, deg: 2). $
The first three terms are exactly the #acr("PDE") for $m$, which is assumed to hold. The nonlinear term $v dvp(v,s)$ is assumed to vanish for small perturbations $v$. Resubstituting $v=u-m$ yields the linearized Burger's equation
$ dvp(u, t) + dvp(u, s)m + dvp(m,s) u = nu dvp(u,s,deg: 2) + m dvp(m,s). $

The simplest choice for $m$ is the constant zero function. It is a solution, since Burger's equation is homogenous. For $m=0$, the linearized #acr("PDE") is $ dvp(u, t) = nu dvp(u,s,deg: 2)$, which is the original Burger's equation without the nonlinear term. Hence, this is a strong simplification of the equation. \
A second possibility is to linearize around the solution of the Gaussian operator's prediction. This entails predicting a trajectory without #acr("PDE") conditioning first, and then doing a second prediction with #acr("PDE") conditioning linearized around the previous prediction. This could even be done iteratively, but here, only the effect of one subsequent conditioning is analyzed. \
The collocation grid for the #acr("PDE") condition is chosen exactly as the prediction grid ($n_T=70, n_S=80$). If the grids were not equal, interpolation would have to be performed.
Because the linearization function is different for each trajectory in this setting, the functional conditioning must be recomputed for each test set sample.

@fig:RMSE-linearization compares the #acr("PDE") linearization schemes with the baseline $u|D$. With linearization around zero, the accuracy suffers, whereas with linearization around the previous prediction, performance is similar to the baseline. Calibration improves as seen in @fig:Calibration-linearization. \
For the linearization around zero, the calibration is even better, but this can be attributed to the predictions becoming worse, which naturally reduces overconfidence.

#figure(
  image("Figures/Burgers/PDE/RMSE-Linearization.pdf", width: 100%),
  caption: [Comparison of RMSE between models with PDE conditionings using different linearizations. \
  #hash-link("3a4aef0c")],
) <fig:RMSE-linearization>

#figure(
  image("Figures/Burgers/PDE/Calibration-Linearization.pdf", width: 100%),
  caption: [Comparison of calibration between models with PDE conditionings using different linearizations. \
  #hash-link("3a4aef0c")],
) <fig:Calibration-linearization>

This comparison uses a conditioning uncertainty of $tau=0.1$. The conditioning uncertainty is a free hyperparameter that can be tuned to capture the error from linearization. \
@fig:RMSE-uncertainty compares different values of $tau$. $tau=infinity$ denotes the prediction without #acr("PDE") conditioning. \
For $tau=1$, the prediction is better than this baseline.
Total #acr("CRPS") is reduced from $0.025$ to $0.02$ through #acr("PDE") conditioning with $tau=1$, and further tuning of $tau$ might improve this result.


#figure(
  image("Figures/Burgers/PDE/RMSE-uncertainty.pdf", width: 100%),
  caption: [Comparison of RMSE between models with PDE conditioning around previous prediction at dfferent conditioning uncertainties.
  #hash-link("fdd91cb2")],
) <fig:RMSE-uncertainty>


=== Out-of-Distribution Evaluation

To further analyze the performance of #acr("PIGO") it is evaluated on #acr("OOD") data. The model without physical conditioning (#acr("GO")) is compared to the model with conditioning on #acr("BC") and integral constraint (#acr("PIGO")) on three different types of #acr("OOD") data:
- Trajectories with #acrpl("IC") sampled not from the original distribution, but from a diffused noise distribution. @fig:OOD-IC-Comparison compares ten samples from both distributions to visualize the difference.
- Trajectories on a wider domain with $S_"max"=6$. The parameters given to the model for inference are still the #acr("IC") discretizations on $[0,5]$, so the model does not receive information on the new interval $[5,6]$. This is visualized in @fig:OOD-S-Comparison.
- Longer trajectories with $T_"max"=6$.

All of these three test sets have $n_P_"test"=100$ samples.

#figure(
  image("Figures/Burgers/OOD/IC-Comparison-IC.pdf", width: 100%),
  caption: [IC samples from the distribution used for #text(fill: TUdark)[training and conditioning] and samples from a different, diffused noise distribution for #text(fill: TUred)[testing]. #hash-link("fca27054")],
) <fig:OOD-IC-Comparison>

#figure(
  image("Figures/Burgers/OOD/IC-Comparison-S.pdf", width: 100%),
  caption: [IC samples from the distribution used for #text(fill: TUdark)[training and conditioning] and samples from the same distribution on a #text(fill: TUred)[wider domain]. #hash-link("3b9da0ce")],
) <fig:OOD-S-Comparison>

@fig:OOD-IC-RMSE, @fig:OOD-S-RMSE and @fig:OOD-T-RMSE compare the #acrpl("RMSE") on these sets, with and without functional conditioning, respectively. The functionals are identical to above, and they also hold for all of the #acr("OOD") data. The comparison shows almost no differences for the #acr("OOD") #acrpl("IC"). However, calibration (see @fig:OOD-Calibration) improves measurably. \
On the wider domain, the #acrpl("RMSE") are much larger. This is probably because the model has learned the #acr("BC") between $s=0$ and $s=5$, which is no longer true. The functional conditioning improves on this, as it lowers the #acrpl("RMSE") at the new boundaries. However, it also lowers the posterior uncertainty such that the model becomes overconfident (@fig:OOD-Calibration). \
Lastly, the model is asked to predict on the interval $t in [5,6]$, which it has never seen before. Here, the functionals do not improve the accuracy of the model. The functionals relate the solution values at different $s$ with each other. For $t>5$, none of the values have been observed, so these specific functionals relate only unknown quantities with each other.

#figure(
  image("Figures/Burgers/OOD/RMSE-IC.pdf", width: 100%),
  caption: [RMSE comparison between #text(fill: TUdark)[$u|D$] and #text(fill: TUred)[$u|D,"BC","INT"$] on OOD ICs. #hash-link("fca27054")],
) <fig:OOD-IC-RMSE>


#figure(
  image("Figures/Burgers/OOD/RMSE-S.pdf", width: 100%),
  caption: [RMSE comparison between #text(fill: TUdark)[$u|D$] and #text(fill: TUred)[$u|D,"BC","INT"$] on a wider domain. #hash-link("3b9da0ce")],
) <fig:OOD-S-RMSE>

#figure(
  image("Figures/Burgers/OOD/RMSE-T.pdf", width: 100%),
  caption: [RMSE comparison between #text(fill: TUdark)[$u|D$] and #text(fill: TUred)[$u|D,"BC","INT"$] for a longer time interval. #hash-link("56abb023")],
) <fig:OOD-T-RMSE>

#figure(
  image("Figures/Burgers/OOD/Calibration.pdf", width: 100%),
  caption: [Calibration comparison between $u|D$ and $u|D,"BC","INT"$ on the three different #acr("OOD") test sets. \ #hash-link("3b9da0ce")],
) <fig:OOD-Calibration>

=== FNO Comparison

To evaluate the performance of #acr("PIGO"), its predictions on Burgers Equation are compared to those from a trained #acr("FNO").
To make the comparison fair, the #acr("FNO") receives exactly the same data as the #acr("PIGO").
The training and conditioning data set discretization is much sparser than the prediction grid, and also different from the discretization of the initial condition. \
This complicates learning the #acr("FNO"), because its architecture predicts the same number of points as it receives. For the spatial discretization, this is resolved by letting the #acr("FNO") work on the dense prediction grid, and masking the loss function to the predicted values that correspond to the points in the dataset. For the time dependence, it is standard  to learn the time stepping operator $u(t,s) mapsto u(t+ delta t, s)$ and applying it autoregressively to obtain the full trajectory. However, learning the time stepper between the training time steps $delta t$ would make it impossible to infer predictions on the test grid with finer resolution. An alternative is to learn the operator directly on bivariate functions $u(t=0,s) mapsto u(t,s)$. This is possible in the #acr("FNO") architecture by generalizing the spectral convolution operator to act on bivariate functions via the two-dimensional Fourier transformation. This approach has the problem that it assumes periodic boundaries not just in the spatial domain, but also in the time domain. For Burgers equation, this is violated. Generally, the amplitudes of the solution of Burgers equation decrease over time, which means that the function values at the beginning of time are very different from the end of time. A priori, it is unclear whether padding of the time domain is able to adequatly remedy this. \
Therefore, another approach is chosen here:
Time is seen as a second input feature to the model, with time values passed on a second input channel. The #acr("FNO") is trained to predict the operator $(u(t=0,s), t) mapsto u(t,s)$. \
The model then uses the one-dimensional Fourier transforms on the spatial domain, for which the assumption of periodicity is true. The additional explicit time input is lifted and combined with the other channels in the model to predict the trajectory at that point in time.

The implementation uses ``` norax``` by #cite(<norax>, form: "prose"). It uses eight layers, each with $64$ hidden channels and $16$ retained Fourier modes. In total, the model has just under $1.1$ million real trainable weights.#footnote[The weights of the spectral convolution are complex, so they are counted twice for this figure.]
The model is trained twice, once on a dataset that has the size of the training data of #acr("PIGO") ($n_P_"train" = 5000$) and once on the size of the conditioning data set ($n_P_"cond" = 512$). Due to the different epoch lengths of these training runs, the exponentially decaying learning rate schedules used different parameterizations, but the same base learning rate of $0.001$. The model using less data achieved the best validation loss after five epochs, while the model using more data took twelve epochs to reach the best validation loss before early stopping.


@fig:fno-comparison-sparse compares the #acrpl("RMSE") of the #acr("FNO") trained on the smaller dataset, the #acr("GO") ($u|D$ in the previous plots) and #acr("PIGO") ($u|D,"BC","INT"$ in the previous plots). The #acr("GO") without physics-conditioning has a worse mean #acr("RMSE") than the #acr("FNO"), and especially the maximum #acr("RMSE") across the test trajectories is worse. #acr("PIGO") improves on #acr("GO"), delivering very similar accuracy to the #acr("FNO").
For this comparison, the number of training trajectories of the #acr("FNO") matches the number of conditioning trajectories of the #acr("GO"), but it ignores the training set of the #acr("GO").

#figure(
  image("Figures/Burgers/FNO/Sparse.pdf", width: 100%),
  caption: [Comparison of RMSE between #text(fill: TUdark)[FNO] (trained on $512$ trajectories), #text(fill: TUred)[GO] and #text(fill: TUgold)[PIGO] (conditioned on $512$ trajectories). #acr("PIGO") is competitive with #acr("FNO"). #hash-link("f2370d88")],
) <fig:fno-comparison-sparse>

A second comparison shown in @fig:fno-comparison-dense mitigates this by comparing the #acr("FNO") trained on $5000$ trajectories with the (PI)GO trained and conditioned on $5000$ trajectories. Here, all three models perform similarly. The GO has a large error at the right domain boundary. \
This is because the training data grid does not include the endpoint, and hence, the point is further away in space from the training data than any other point. Its stationary kernel assigns low covariances between points close to $s=0$ and $s=5$.
The #acr("FNO") does not suffer from the same problem because it has an inductive bias of periodicity in space. \
The physics conditioning in the #acr("PIGO") enforces the periodic boundary condition directly and thus reduces the error at $s=5$. \
Globally, it can however not improve the accuracy of the #acr("GO"). This is likely because the $l_"BC" + l_"INT"=300$ physical conditions are unable to significantly improve the model conditioned on $n_P_"cond" times n_T_"train" times n_S_"train" = 1.400.000$ data conditions.

All in all, #acr("PIGO") achieves a similar performance to the #acr("FNO") at both of the tested scales.

#figure(
  image("Figures/Burgers/FNO/Dense.pdf", width: 100%),
  caption: [Comparison of RMSE between #text(fill: TUdark)[FNO] (trained on $5000$ trajectories) and #text(fill: TUred)[GO] and #text(fill: TUgold)[PIGO] (trained & conditioned on $5000$ trajectories). All three models perform similar. #hash-link("fc6bcc2b")],
) <fig:fno-comparison-dense>


== Wave Equation
<sec:Wave>

This example concerns the one-dimensional wave equation @exponax:
$ (partial^2 u)/(partial t^2) = c^2 (partial^2 u)/(partial x^2), quad c=1 $
Like in the Burger's equation example, the problem is to learn the dynamics from the initial condition. However, here, the problem is more difficult:
The initial condition is formed via multiplication of a random-variance Gaussian curve with a random Gaussian field. Additionally, another random Gaussian field determines the initial velocity $(partial u)/(partial t)$. Samples of the initial displacement are shown in @fig:Wave-IC-Samples. The resulting trajectory shown in @fig:Wave-Exemplary-Trajectory is oscillatory and its peaks move from the middle of the domain to the outsides. \
Hence, the solution varies strongly across time.
These dynamics could be interpreted as an initial disturbance in water levels for example through a seaquake, and resulting waves propagating from its origin. However it must be said that the setup makes no claim to be a realistic simulation of this exact scenario.

#figure(
  image("Figures/Wave/IC-Samples.pdf", width: 100%),
  caption: [Ten exemplary initial condition samples from the distribution. Initial velocities not shown. #hash-link("2adef811")],
) <fig:Wave-IC-Samples>

#figure(
  image("Figures/Wave/Exemplary-Trajectory.pdf", width: 100%),
  caption: [An exemplary ground truth trajectory following the wave equation. #hash-link("b08f8658")],
) <fig:Wave-Exemplary-Trajectory>

=== Model

The initial condition is parameterized by discretizing its displacement and velocity at $32$ points from the interval $[1.5, 2.5]$ each, and concatenating the resulting vectors. Points outside this interval are not included because they are always zero, which the model must learn from the data.
The training data is discretized on the whole domain $t in [0,1], s in [0,4]$ at $n_t_"train"=16$ and $n_s_"train"=20$ points. The number of trajectories in the datasets are $n_P_"train"=1024$, $n_P_"cond"=512$ and $n_P_"val"=128$ points.

The model's parameter kernel maps the $64$ input parameters to an eight-dimensional Matérn-$3\/2$ base kernel, through a single hidden layer with dimension $32$. The kernel on $XX$ is a Matérn-$5\/2$ kernel for the same reason as in Burger's equation (see @sec:Burgers-Model). \
The parameters are once again fit using Adamw, with a batch size of $32$ and a cosine decay learning rate schedule peaking at $0.2$ after warmup.

=== Results

#figure(
  image("Figures/Wave/GO-Example.pdf", width: 100%),
  caption: [The Gaussian operator's #text(fill: TUred)[prediction] on the #text(fill: TUdark)[example trajectory] from @fig:Wave-Exemplary-Trajectory. General solution shape is captured, but amplitudes are wrong. #hash-link("ef263964")],
) <fig:Wave:GO-Exemplary-Trajectory>

@fig:Wave:GO-Exemplary-Trajectory shows an example prediction of the trained and conditioned Gaussian operator. The prediction follows the general shape of the solution, indicating that the overall dynamics of the solution operator are captured. However, the model does not fit the exact form of the waves, with its predictions staying too close to the zero prior. Also, the model is strongly underconfident. Its posterior standard deviation is too large given its accuracy especially in the areas where the ground truth is zero.
The reason is likely that a single stationary kernel is unable to capture the different lengthscales where the solution is close to zero and smooth, and where it changes rapidly at the wavefronts. \
To improve on this, conditioning on the #acr("PDE") is introduced. Unlike Burger's equation, the wave equation is linear, making this possible without linerization. The #acr("PDE") is enforced at $100$ collocation points in time and $200$ points in space. The uncertainty is $tau=0$, because the #acr("PDE") condition is exact. @fig:Wave:PIGO-Exemplary-Trajectory shows the resultant physics-informed Gaussian operator's prediction on the same example. In comparison to @fig:Wave:GO-Exemplary-Trajectory, the predictive mean is closer to the true solution at the wave peaks. The posterior standard deviation is reduced greatly, reducing the model's underconfidence.
#figure(
  image("Figures/Wave/PIGO-Example.pdf", width: 100%),
  caption: [The physics-informed Gaussian operator's #text(fill: TUred)[prediction] on the #text(fill: TUdark)[example trajectory] from @fig:Wave-Exemplary-Trajectory. Accuracy and confidence improve in comparison to @fig:Wave:GO-Exemplary-Trajectory.  #hash-link("ef263964")],
) <fig:Wave:PIGO-Exemplary-Trajectory>
The evaluation on $100$ test trajectories confirms these observations. @fig:Wave:RMSE-PIGO compares the #acr("RMSE") with and without #acr("PDE") conditioning.

#figure(
  image("Figures/Wave/RMSE-PIGO.pdf", width: 100%),
  caption: [Comparison of RMSE between #text(fill: TUdark)[GO] and #text(fill: TUred)[PIGO] that is conditioned on the #acr("PDE"). Accuracy improves across time & samples and oscillations reduce across space.  #hash-link("2875340d")],
) <fig:Wave:RMSE-PIGO>
The conditioning improves the predictions's accuracy across samples and time. Across space, the conditioning smoothes the RMSE curve that oscillates due to the model's single lengthscale across space.
The model calibration (see @fig:Wave:Calibration-PIGO) also improves considerably. While the #acr("GO") is very underconfident, the #acr("PIGO") shows rather good calibration. \
Improved accuracy and calibration together yield an improvement in total #acr("CRPS") from $0.017$ to $0.009$ through physics-conditioning.

#figure(
  image("Figures/Wave/Calibration-PIGO.pdf", width: 100%),
  caption: [Comparison of calibration between #text(fill: TUdark)[GO] and #text(fill: TUred)[PIGO]. Calibration with #acr("PDE") conditioning is very good in comparison to underconfident #acr("GO"). #hash-link("2875340d")],
) <fig:Wave:Calibration-PIGO>


== Gravitational Wave Surrogate Modelling
<sec:GW>

This section concerns surrogate modelling of #acrpl("GW"), a practically very relevant problem in astrophysics @GW-Surrogates-General. #acrpl("GW") are very weak signals emitted by accelerating masses. When two massive black holes spiral around each other and merge, they emit a characteristic gravitational waveform that can be detected on earth through for example the Laser Interferometer Gravitational-Wave Observatory (LIGO) @LIGO.
These signals are important for several reasons such as the validation of general relativity theory, advances in the quantum field theory of gravity and understanding of galaxy evolution @NR-Cost.

To make these advancements, the detected signals must be mapped to parameters of the black hole merger such as the individual masses and spins as well as the initial separation and eccentricity of the system.
To solve this inverse problem, approximate machine learning methods such as DINGO have been developed @Dingo, using neural posterior estimation, a kind of #acr("SBI") @NPE @NPE-differentiable.
This and similar methods promise quick inference on the growing amount of signals produced by existing and future detectors, but they rely on large amounts of examples of the forward problem, mapping from the source parameters to the gravitational waveform, in order to learn the solution to the inverse problem. The solution of the forward problem is possible through #acr("NR") simulations that solve the Einstein field equations (@einstein-equations) for a given system. However, these simulations require on the order of $10^6 - 10^7$ CPU hours per simulated merger, making them prohibitively expensive for creating machine-learning scale datasets. The field has therefore turned to developing fast approximate methods for gravitational waveform modelling.

=== Existing Methodology

Most commonly, the parameters of interest are split into intrinsic and extrinsic parameters. The former represent parameters of the binary black hole merger such as the masses $m_1$, $m_2$ and spins $s_1$, $s_2$, while the latter represent parameters that affect the form of the signal as received on earth, such as the distance $d$ and direction $(theta, phi.alt)$ of the detector relative to the merger's reference frame. This distinction is useful because the signal as received on earth can be computed in a simple way from the signal as it is emitted, given the extrinsic parameters. This decoupling of extrinsic and intrinsic parameters is canonically performed through the spherical harmonics decomposition of the signal in the reference frame of the merger:
$ h_S (t, theta, phi, p) = sum_(l=2)^infinity sum_(m=-l)^l h_S^(l m) (t,p)med attach(Y_(l m), tl: -2)(theta,phi.alt) $<eq:sh-decomposition>

$h_S (t, theta, phi.alt, p)$ is the complex time-series of the #acr("GW") signal as a function of the angles $theta, phi.alt$ and the intrinsic parameters $p$, which is decomposed into time-series $h_S^(l m) (t,p)$ that are independent from any extrinsic parameters and the spin-weighted spherical harmonics $attach(Y_(l m), tl: -2)(theta,phi.alt)$ that depend only on the angles giving earth's position in the merger's reference frame.
Additionally, the distance $d$ rescales the amplitude of the signal.

Surrogate models only predict $h_S^(l m) (t,p)$ given the intrinsic parameters $p$ for modes $(l,m)$ up to some cutoff $l_"max"$. Higher order modes are ignored because their contribution to $h_S$ is small in comparison to the first few modes.
$h_S$ is complex because it encodes two real polarizations of the waveform: $h_S = h_+ - i h_times$.
For this reason, every individual mode $h_S^(l m)$ is also complex. To model these as complex time series dependent on $p$, each mode is split into an amplitude series $A(h_S^(l m) (t,p))$ and phase series $phi(h_S^(l m) (t,p))$. Some models also operate on the spectral domain, handling frequency series instead of time series.

The majority of #acr("GW") surrogate models use #acr("ROM") to model the individual mode amplitude and phase series @GWSurrogate. Here, a finite basis of the matrix of training waveform series is constructed for each mode and amplitude/phase, through for example the singular value decomposition. These bases are denoted $\{cal(B)_(A, t_"basis")| t_"basis" in T_"basis"\}, quad \{cal(B)_(phi, t_"basis")| t_"basis" in T_"basis"\}$ They enable the lossy reconstruction of the mode series from its values at a fixed number of time points:
$
A(h_S^(l m) (t, p)) approx  sum_(t_"basis" in T_"basis") cal(B)_(A, t_"basis") (t) med A(h_S^(l m) (t_"basis" ,p))\
phi(h_S^(l m) (t, p)) approx  sum_(t_"basis" in T_"basis") cal(B)_(phi, t_"basis") (t) med phi(h_S^(l m) (t_"basis" ,p))\
 $
Through this, the problem is further reduced to modelling the amplitude and phase as a function of $p$ only at specific times $t_"basis"$, not the whole domain of $t$. Existing methods finally use machine learning to model these mode values at specific time values. \
For each $l in [2,...,l_"max"]$, $m in [-l,...,l]$, amplitude/phase and $t_"basis" in T_"basis"$, they build an independent model for $A(h_S^(l m) (t_"basis" ,p))$ / $phi(h_S^(l m) (t_"basis" ,p))$ as a function of $p$. In most cases, the model is based on interpolation or least-squares regression, but some newer models also use #acrpl("GP") @GW-Surrogates-General @GW-Surrogates-General_2 @GW-Surrogate-With-GP. \
The recent and competitive ``` NRSur7dq4v2``` model uses $l_"max"=5$ and a varying number of retained basis elements for each $(l,m)$, chosen via cross-validation @surrogate. The actual number is given for only the $l=2, m=2$ mode with $|T_"basis"|=27$. Assuming that the surrogate uses this number for all modes and respecting that it models the inspiral and merger phase independently, the model would use $sum_(l=2)^5 sum_(m=-l)^l |\{"Inspiral", "Merger"\}| |\{"Amplitude", "Phase"\}| |T_"basis"| = 3456$ independent regressions on the intrinsic parameters. While this number is probably inaccurate because the actual number of retained basis elements is different for each mode, it highlights the fact that these surrogates combine many simple models in order to construct the full surrogate solution.

=== Novel Modelling Approach

The novel approach is to learn $A(h_S^(l m) (t,p))$ and $phi(h_S^(l m) (t,p))$ directly for each mode using the Gaussian operator. The input variables are split into the dependence on the parameters $p$ and time $t$. This enables inference for arbitrary $t$ with a single model, unlike the #acr("ROM") approach, where a tradeoff between reduced accuracy with fewer basis elements and more necessary models with more basis elements exists.

The Gaussian operator can predict the amplitude/phase on a dense time grid without incurring errors from a reduced basis set, and it is still tractable even for a conditioning set that is sampled densely across parameters and time, due to its efficient implementation.
Alternatively, it would be possible to still follow the reduced order modelling approach. \
The #acr("GO") on parameters and time would enable inference at arbitrary $t_"basis"$, fixing the basis size $|T_"basis"|$ at runtime in order to reach a desired accuracy. However, this approach is not pursued in this thesis.

Instead, one model for amplitude and phase of each mode with $l_"max"=2$ is trained and evaluated on a dense time grid for predictions. For competitive surrogate models, higher $l$ modes would have to be included, but the scope of this example is to test the general applicability of the novel method, not to build a state of the art model. For this, a comparison between predicted waveforms from modes with $l_"max"=2$ with ground truth waveforms from simulated data of the same modes is sufficient.

Similarly, while a competitive model would use #acr("NR") data for training and conditioning, data from the surrogate ``` NRSur7dq4v2``` is used instead, because it is quicker to obtain.
The modelled parameters $p$ include the mass ratio between the two black holes $q in [1, 4]$ and the individual spin components from both black holes $s_1, s_2 in [-0.4, 0.4]^3$, constituting seven intrinsic parameters in total. The parameter ranges are very similar to the ranges that ``` NRSur7dq4v2``` is trained on. For each model, the train set includes $1024$ samples at a time resolution of $128$ points, the conditioing set uses $2000$ samples at a time resolution of $256$ points and the validation set uses $256$ samples at a time resolution of $100$ points.

The modelling of the time dependency especially of the amplitude proved quite tricky. Typical curves have varying long-timescale behavior that depends on the parameters, a sharp peak near the end, and a flat plateau shortly thereafter. They also exhibit oscillations and additional fine-timescale behavior (see @fig:GW:21-Amplitude-Example).
Extensive experimentation with normalization, variable transformations, choice of kernels and training were performed in order to achieve a good model.
An exponential transformation of the dimensionless time input proved especially useful: Time is mapped nonlinearly to the interval $[0,1]$ such that a linear spacing in the transformed time units corresponds to a logarithmic spacing in the original time units.
Through this transformation, the oscillations in the input signal have approximately constant period. This enables a stable fit with an #acr("RBF")-kernel on the time domain, whereas without this transformation, even combinations of stationary and nonstationary kernels exhibited unstable optimization through vanishing or exploding kernel hyperparameters.
The kernel on parameter space is, just like in the other examples, a Matérn-$3\/2$ base kernel with a feed-forward feature transformation that maps the seven input parameters through hidden layers of dimensions $[16, 8, 8]$ to the base kernel dimension of eight. This final configuration is chosen through optimization on the validation set and fixed across all models.

Even though the underlying physics governing the gravitational waveform shape is described by #acrpl("PDE") (the Einstein equations), there are no informative functionals for the individual mode amplitudes and phases that hold across parameters. For this reason, this example uses only the #acr("GO") without physics conditioning.

=== Results

@fig:GW:21-Amplitude-Example shows an exemplary prediction for the amplitude of mode $l=2,m=1$ in the transformed and normalized variables. The prediction follows the general long-timescale shape, peak and following decrease to zero of the curve. However, the oscillations and fine-timescale behaviour are not matched well. The posterior standard deviation is small given the model's accuracy, meaning that the model is overconfident.
@fig:GW:21-Phase-Example shows the phase prediction for the same mode and example. Here, the fit is much better. This is because the functional form of the phases is much simpler than that of the amplitudes.

#figure(
  image("Figures/GW/21-Amplitude-Example.pdf", width: 100%),
  caption: [Exemplary #text(fill: TUred)[prediction] of the model for the #text(fill: TUdark)[amplitude of mode $l=2, m=1$]. #hash-link("a06a2119")],
) <fig:GW:21-Amplitude-Example>

#figure(
  image("Figures/GW/21-Phase-Example.pdf", width: 100%),
  caption: [Exemplary #text(fill: TUred)[prediction] of the model for the #text(fill: TUdark)[phase of mode $l=2, m=1$]. #hash-link("4beb6f70")],
) <fig:GW:21-Phase-Example>

Collecting the mean predictions across all modes and combining them according to the decomposition @eq:sh-decomposition yields the predicted waveform. @fig:GW:Reconstructed-Waveform-Example shows one such prediction versus the ground truth, split into the two polarizations $h_+$ and $h_times$. #footnote[The posterior distribution of $h_+$ and $h_times$ is not Gaussian, because of the nonlinear dependence on the predicted phase. While it would still be possible to push forward the standard deviation through this transformation in closed form, this is omitted here; and only the prediction from the posterior means is shown.] The variables are transformed back to the original dimensionless units commonly used in #acr("GW") analysis. Visually, the prediction matches the ground truth very well during the early inspiral phase, but noticeable errors occur later in the inspiral and during the merger. The phases align well, whereas the amplitudes are wrong. This aligns with the obervations from @fig:GW:21-Amplitude-Example and @fig:GW:21-Phase-Example.
#figure(
  image("Figures/GW/Reconstructed-Waveform-Example.pdf", width: 100%),
  caption: [Exemplary #text(fill: TUred)[waveform polarizations reconstructed from the predicted modes], compared with the #text(fill: TUdark)[ground truth]. Note the stretched x-axis for $t>-500$, which focuses the merger phase. Phases match wel, while amplitudes show noticeable errors in the late inspiral and merger. #hash-link("557d80de")],
) <fig:GW:Reconstructed-Waveform-Example>
To make a quantitative analysis of the model's performance, it is used for prediction on a test set of $100$ examples. Evaluation uses the mismatch, a normalized metric that measures the deviation from a perfect overlap between two polarizations @GW-Surrogate-With-GP:
$ cal(M)(h_1, h_2) = 1 - braket(h_1, h_2)/sqrt(braket(h_1, h_1)braket(h_2, h_2)),quad braket(h_i, h_j) = 4 "Re"(integral_(f_min)^(f_max) h_i (f) h_j^*(f) med d f) $
The implementation for this metric uses a script by Maximilian Dax. The sole modification is the application of the Fourier transform to the input polarizations which is necessary because the polarizations are predicted as time series whereas the metric is computed from frequency series. Competitive surrogates achieve a mismatch on the order of $10^(-5)$.
@fig:GW:Mismatch-Boxplot shows the distribution of mismatches across the $100$ test samples for both polarizations, along with a table of the mean and median. The majority of mismatches is below $10^(-1)$, but with mean and median above $10^(-2)$, the model is far away from competitive performance levels.

However, this is not a conceptual barrier for the model. It is to expect that with more egineering work (a better fit of the amplitudes with more elaborate kernel design, more conditioning data, splitting the model between inspiral and merger phase similarly to what ``` NRSur7dq4v2``` does, etc.), the performance can be improved drastically.

#figure(
  grid(
    columns: (60%, 40%),
    gutter: 1em,
    align: horizon,

    image("Figures/GW/Mismatch-Boxplot.pdf", width: 100%),

    table(
      columns: (auto, auto, auto),
      inset: 8pt,
      align: horizon,
      table.header(
        [*Mismatch*], [$h_+$], [$h_times$],
      ),
      [Mean], $0.059$, $0.084$,
      [Median], $0.027$, $0.050$,
    ),
  ),
  caption: [
    Distribution of mismatches for the predicted polarizations across samples (left), alongside mismatch summary statistics (right). Mismatches are between $10^(-2)$ and $0.5$, with significant density in the lower range. \ #hash-link("4beb6f70")
  ],
) <fig:GW:Mismatch-Boxplot>



== Navier Stokes
<sec:Navier>

This example concerns the two-dimensional Navier-Stokes equation in streamfunction-vorticity formulation @exponax:
$ dvp(u, t) + b (vec(1, -1) dot.o nabla (laplace^(-1) u)) dot nabla u = lambda u + v nabla u $
where $b=1$ is the vorticity convection scale, $lambda$ is the drag coefficient and $v$ is the diffusion coefficient. This example is different to the first two examples not only because it considers a different #acr("PDE"), but because the solutions are defined on a two-dimensional spatial domain, which requires more training data points on $XX$. Also, the operator does not learn the solution from an initial condition, but for varying coefficients $(lambda, v)$ for a fixed initial condition. This fixed initial condition is chosen as two Gaussian blobs on the spatial domain (shown in the top row of @fig:Navier:Problem-Examples. The space from which the parameters are sampled is large, spanning four orders of magnitude for drag and diffusivity. For the datasets, the parameters are sampled log-uniformly, as shown in @fig:Navier:Parameter-Coverage.
Because of the large parameter space, the time development from the initial condition is very different. In @fig:Navier:Problem-Examples, the final state at $t=2$ for each of the four extremal parameter settings is shown.
The dataset sizes are $n_P_"train"=1000$, $n_P_"cond"=512$ and $n_P_"val"=64$. All of them contain values at $20$ time points and $20$ spatial points per dimension, leading to $n_X=8000$.

#figure(
  image("Figures/Navier/Parameter-Coverage.pdf", width: 100%),
  caption: [Parameters in the different datasets. Parameters span a large interval with log-uniform sampling. \ #hash-link("44a7e0a7")],
) <fig:Navier:Parameter-Coverage>

#figure(
  image("Figures/Navier/Problem-Examples.pdf", width: 100%),
  caption: [Fixed initial condition (top) and four states at the last timepoint $t=2$ for the four extremal parameter settings. Notice the different axis scale for $lambda=10^0, v=10^(-5)$. #hash-link("44a7e0a7")],
) <fig:Navier:Problem-Examples>


The model uses a Matérn-$5\/2$ kernel on the three-dimensional $XX$-domain to ensure sufficient differentiability for conditioning on the #acr("PDE"). For $PP$, it uses a deep kernel that transforms the two input parameters through two $32$-dimensional hidden layers to a four-dimensional Matérn-$3\/2$ base kernel.

For training, the batch size is two; chosen smaller than in the other experiments because of the larger $n_X$. Other than that, training follows the same setup as in the other examples, stretched over more steps due to the smaller batch size.

=== PDE Conditioning

After training and data conditioning, the Gaussian operator is additionally conditioned on the #acr("PDE").
The Navier-Stokes equation must be linearized first because the physics conditioning assumes linear functionals. The linearization is performed around a reference solution $m$ with perturbation $p=u - m$.
A similar derivation like for Burger's equation yields the linearized Navier-Stokes equation
$ dvp(u, t) + b (vec(1,-1) dot.o nabla Delta^(-1) m) dot nabla u + b (vec(1,-1) dot.o nabla Delta^(-1) u) dot nabla m = - lambda u - v Delta u. $
In the conditioning functional, this equation is evaluated on a grid of $20$ time points and $25$ spatial points per dimension.
The considered reference solutions are $m eq.triple 0$ and the prediction of the Gaussian operator without physics-information.
For $m eq.triple 0$, the condition simplifies to $dvp(u, t)= - lambda u - v Delta u$.
When $m$ is the previous prediction, the values of $m$ need not be interpolated, because the grid of functional condition points corresponds exactly to the test data grid with stride two, so the values are known at the needed locations. Derivatives of $u$ are computed using autodifferentiation, and derivatives of $m$ are computed using the Fourier spectral method. This is suited well because $m$ is given on a discrete, regular grid with periodic boundaries. The conditioning functional is computed for every test set sample with the corresponding values for $lambda$, $v$ and $m$.

@fig:Navier:RMSE-Linearizations compares the #acr("GO") without physics conditioning with the #acr("PDE") conditioning around zero and the previous prediction with uncertainty $tau=0.1$ on $100$ test samples.
It is evident that #acr("PDE") conditioning improves the accuracy, but the linearization function does not seem to make as much of a difference. It also slightly improves calibration (see @fig:Navier:Calibration-Linearization).

#figure(
  image("Figures/Navier/RMSE-linearizations.pdf", width: 100%),
  caption: [Comparison of #acr("RMSE") with #acr("PDE") linearization scheme #text(fill: TUred)[around zero], #text(fill: TUgold)[around previous prediction] and #text(fill: TUdark)[baseline] without #acr("PDE") conditioning. Both schemes similarly improve on the baseline. #hash-link("a793a705")],
) <fig:Navier:RMSE-Linearizations>
#figure(
  image("Figures/Navier/Calibration-linearizations.pdf", width: 100%),
  caption: [Comparison of calibration with #acr("PDE") linearization scheme #text(fill: TUred)[around zero], #text(fill: TUgold)[around previous prediction] and #text(fill: TUdark)[baseline] without #acr("PDE") conditioning. Improvements over the baseline are marginal. #hash-link("a793a705")],
) <fig:Navier:Calibration-Linearization>

The functional uncertainty $tau$ is a free hyperparameter in this setup. For $tau=infinity$, the prediction is expected to equal the prediction without functional constraint: $ lim_(tau -> infinity) u|D,"PDE" = u|D $ With $tau=0$, the operator is conditioned exactly on a functional that is only approximately true due to the linearization. @fig:Navier:RMSE-tau compares the #acr("RMSE") with different values of $tau$ on a test set of $25$ samples. The prediction labelled with $tau=infinity$ is the #acr("GO") prediction, and the prediction with $tau=100$ already aligns very well. For the smaller tested values, including $tau=0$, the performance differences are minimal. The same is true for calibration (see @fig:Navier:Calibration-tau).

#figure(
  image("Figures/Navier/RMSE-tau.pdf", width: 100%),
  caption: [Comparison of #acr("RMSE") for different #acr("PDE") condition uncertainties $tau$. #text(fill: TUgold)[$tau=0.1$], #text(fill: TUblue)[$tau=0.01$] and #text(fill: TUgray)[$tau=0$] perform equally well, while #text(fill: TUred)[$tau=100$] converges to the unconditioned prediction (#text(fill: TUdark)[$tau=infinity$]). #hash-link("04ee7807")],
) <fig:Navier:RMSE-tau>

#figure(
  image("Figures/Navier/Calibration-tau.pdf", width: 100%),
  caption: [Comparison of calibration for different #acr("PDE") condition uncertainties $tau$. Lower condition uncertainties translate to slightly more confident predictions. #hash-link("04ee7807")],
) <fig:Navier:Calibration-tau>

== Runtime analysis

To support the claim of scalability and test its limits, a runtime analysis is performed.

For this, random normal-distributed data is generated and the model uses a two-dimensional Matérn-$3\/2$ kernel in $PP$ and $XX$.
The used hardware is a NVIDIA 2080Ti with eleven gigabytes of dedicated memory.

@fig:Runtime:Training shows the runtime of the data conditioning step on generated datasets of different total size $n_P_"cond" n_X_"cond"$. For comparison, th runtime of just the Cholesky decomposition of the dense Kroencker product of the Gram matrices is shown. The latter runs out of memory beyond $10^4$ total conditioning points, while the efficient implementation can perform the computation for $10^7$ points. Runtimes only start to increase noticeably around $10^6$ conditioning points.

#figure(
  image("Figures/Runtime/Training.pdf", width: 100%),
  caption: [Runtime of the #text(fill: TUred)[data conditioning] in dependence of the total conditioning dataset size $n_P_"cond" n_X_"cond"$ with $n_P_"cond"=10^3$ fixed and $n_X_"cond"$ varied to match the total dataset size. The runtime is sysmmetric in $n_P_"cond"$ and $n_X_"cond"$. Runtime of a #text(fill: TUdark)[dense Cholesky decomposition] on the data Gram matrix for comparison. Errorbars show standard deviation across $30$ independent runs. Double-logarithmic plot.  #hash-link("e1277f9d")],
) <fig:Runtime:Training>


Conditioning on datasets of this size is only useful if inference is also tractable. @fig:Runtime:Inference shows the inference computation's runtime dependence on the conditioning set size. The generated test set has $n_P_"test"=1$ and $n_X_"test"=10^3$. For these values, inference is still tractable for $10^7$ conditioning points on the used GPU.

The inference scales linearly in $n_P_"test"$ and $n_X_"test"$ can be batched across the test set if necessary.

#figure(
  image("Figures/Runtime/Inference.pdf", width: 100%),
  caption: [Runtime of the inference in dependence of the conditioning dataset. #text(fill: TUred)[Red] varies $n_P_"cond"$ while keeping $n_X_"cond"=10^3$ fixed, while #text(fill: TUdark)[gray] varies $n_X_"cond"$ while keeping $n_P_"cond"=10^3$ fixed. Results differ because $n_P_"test"=1, n_X_"test"=10^3$ is asymmetric. Errorbars show standard deviation across $30$ independent runs. Double-logarithmic plot. #hash-link("e1277f9d")],
) <fig:Runtime:Inference>
#pagebreak()
= Discussion

In this thesis, the idea for Gaussian operators from #cite(<Gaussian-Operator>, form: "prose") is combined with deep kernel learning and physics conditioning developed by #cite(<linpde>, form: "prose"). It is tested on four different examples to examine its properties and evaluate its performance in different settings.

== Summary of Results

In the first experiment, the Gaussian operator is used to learn the solution operator of Burger's equation.
It is able to faithfully predict the time development of the solution given unseen initial conditions from a conditioning set of $512$ solutions each at $280$ spacetime points. The model's predictions are highly underconfident in this setting. \
Additionally conditioning the model on just $300$ conditions encoding integral and boundary condition constraints improves the model's accuracy (measured by #acr("RMSE")) by $29%$. #acr("CRPS") improves even more ($40%$ improvement) because besides accuracy, calibration also improves.
Additionally, the conditioned solutions are more physically grounded in the sense that they deviate less from the known integral constraint. \
Physics conditioning helps with generalization to a wider domain, but not with generalization over a longer time horizon or different initial condition shapes.
However, this is likely due to the choice of physical conditions for this example, which only relate quantities along fixed times. Physical conditions involving quantities across time (such as the #acr("PDE") condition) could potentially help generalization across time, but this has not been tested.

Conditioning on the #acr("PDE") is possible through linearization. With appropriately chosen linearization functions, uncertainty and collocation points, this reduces the #acr("CRPS") by $20%$ compared to the Gaussian operator without physics conditioning.

The comparison with an #acr("FNO") trained on the same data shows that the #acr("PIGO") improves on the #("GO") enough to be competitive with the #acr("FNO") in this setting. Here, the physics conditioning delivers the information of periodicity that is an inductive bias within the #acr("FNO") leading to very similar performance at both tested data scales.

The example on the wave equation shows that conditioning on a linear #acr("PDE") is a straightforward method to improve the learned operator's performance in the case that the #acr("PDE") is linear. The conditioning improves errors from a non-optimal modelling in this demanding setting. While the #acr("GO") without physics information is again highly underconfident, the #acr("PIGO") exhibits very good calibration, leading to a $47%$ improvement in #acr("CRPS").

In the practically highly relevant example of gravitational wave surrogate modelling, the Gaussian operator is used to replace multiple independent machine learning models with a single model that generalizes across time. While its demonstrated performance is far behind the state of the art without further engineering work, it demonstrates the versatility and applicability of the novel approach to real-world problems.

The example concerning the Navier-Stokes equation establishes that the method is scalable to problems with three-dimensional solution domain, and that conditioning on the linearized #acr("PDE") can also improve accuracy and calibration. The performance improvement is insensitive to the chosen linearization function and across a large range of functional uncertainty values.

The runtime analysis shows that inference is tractable with conditioning datasets of total size up to $10^7$ on consumer hardware, and superlinear scaling becomes noticeable only around $10^6$.

== Strengths

The proposed physics-informed Gaussian operator algorithm is...

*Amortized:* Gaussian processes with physics-conditioning on #acrpl("PDE") generalize linear #acr("PDE") solvers. With the Gaussian operator addition, they can utilize known trajectories as training data to make quick and accurate predictions on unseen initial value problem instances. Through precomputations with the training and conditioning data, the amortized inference takes only $cal(O)(n_P_"cond"^2 + n_X_"cond"^2)$ time.

*Incorporating physical information:*
It is possible to incorporate a large class of information about the modelled solutions, optionally with attributed uncertainty. \
As demonstrated, this improves the model's accuracy and calibration. It can also provide physical grounding and improve predictions on #acr("OOD") data.

*Flexible:* The parameterization over which the Gaussian operator amortizes can be chosen freely, as long as it can be input into a (deep) kernel. This gives flexibility to amortize over initial conditions, #acr("PDE") parameters. This makes the proposed algorithm applicable to a wide set of problems. @sec:Wave highlights this by amortizing over initial values and initial velocities simultaneously.

*Probabilistic:* The Gaussian operator provides structured uncertainty estimates that depend on the functional's uncertainty and can be calibrated. This is useful for example for downstream tasks with risk assessment or active learning.

*Data-efficient:* The model is particularly suited to settings where data is scarce, since the relative impact of physics-conditioning is larger in this setting and the inference is quicker in comparison to model's with larger conditioning sets.

*Differentiable:* The #acr("PIGO")'s predictions are calculated as compositions of the mean and kernel functions, including neural networks in #acr("DKL"), so it is differentiable. \
Since the implementation uses ``` jax```, autodiff can be used to compute derivatives of predictions. The #acr("PIGO") is thus a differentiable surrogate for (possibly indifferentiable) simulators. This is useful for example for differentiable neural posterior estimation @NPE-differentiable. \
It could potentially also be used to obtain space and time derivatives of the #acr("GO") predictions required for linearization of nonlinear #acrpl("PDE") around #acr("GO") predictions.

== Weaknesses

The algorithm as implemented in this work has a number of weaknesses.

*Kronecker assumption:* In order for the data Gram matrix to factor into Kronecker structure, the assumption of multiplicative kernels in $PP$ and $XX$ must be made (see @eq:multiplicativity. It is unclear how this affects the theoretical properties of the model, such as its expressiveness. However, this assumption has been used successfully in existing research @Gaussian-Operator and does not seem to inhibit
good models in the experiments codnucted in this thesis. \
For Gram matrix Kronecker structure, the second necessary assumption is that the data must contain every combination from $P_"cond"$ and $X_"cond"$. This matches the natural way in which data would be created from numerical methods: Producing trajectories on the same grid for every parameter setting. Also, the same assumption is used in most operator learning settings.


*Neglected data uncertainty:* Assuming $Sigma = 0$ holds the model back from being fully probabilistic. When data comes from a highly accurate numerical simulator, this is not as important, but for other settings, the data can be an important source of uncertainty that is ignored in the curent implementation. It would be possible to extend the algorithm to accept data uncertainty. For diagonal $Sigma$, it would still be possible to efficiently compute linear systems with $k(Z_"cond",Z_"cond") + Sigma$ using the Eigenvalue decomposition. However, the results of these computations would be dense, since the addition with $Sigma$ prohibits a Kronecker factorization.
Hence, subsequent computations in the inference algorithm become slower in this case.

*Scaling of functional conditioning:* The matrix $k(cal(L),cal(L)) in RR^(l times l)$ is dense, and thus, inference with functional conditions costs $cal(O)(l^3)$.
This becomes expensive for functionals that enforce conditions at many collocation points. It is especially problematic when $k(cal(L),cal(L))$ (and its decomposition) must be recomputed for every test trajectory. To counter this, approximate inference techniques can be used @Kiss-GP @IterGP.

*Discretized physical information:* Functionals always act on the solution $u$ as a function of its whole domain. Some conditions only depend on one coordinate while being independent of another. For example, a #acr("BC") is a condition on space that holds independent of time. \
The conditioning acting on the whole domain enforces it only at finite points in time. The number of conditioning points trades how densly the condition is enforced with how large (and thus expensive) the functional becomes.

*No resolution invariance:* The proposed algorithm learns an operator in the sense that it predicts a function that can be evaluated at any point. However, in typical operator learning, the model input is also a (arbitrarily discretized) function, whereas in the Gaussian operator, it is a fixed parameter set. Neural operators exibit resolution invariance when inferring from different discretizations, while the Gaussian operator can only accept one discretization fixed in the modelling stage.

*No calibration guarantee:* On #acr("OOD") data, no guarantees about the prediction of the #acr("DKL") network can be made. Subsequently, the posterior variance could possibly be small on uncorrelated data points, when they are mapped to similar kernel features. This would lead to confident predictions on data that the model should be uncertain about. \
However, standard #acrpl("GP") also have no guarantee of calibration and the problem has not been observed experimentally in the #acr("OOD") data analysis.

== Outlook

The presented method is already very promising in its currently implemented form. Some described weaknesses are not inherent to the method, but can maybe be overcome with smarter implementation.
The previous section already describes how to incorporate data conditioning uncertainty into the model. This would make the model fully probabilistic and it would be interesting to measure how much this slows down inference in practice.

To make the method scale even better especially in high-dimensional cases, it would be possible to split the kernel on $XX$ even further, for example into $k_TT$ and $k_SS$ on time and space. This would be possible because all the algebraic tricks for the Kronecker product generalize to more than two Kronecker factors.
Inference would then cost $cal(O)(n_P_"cond"^2 + n_T_"cond"^2 + n_S_"cond"^2)$ instead of $cal(O)(n_P_"cond"^2 + (n_T_"cond" n_S_"cond")^2)$.

Extension to a multivariate model would also be possible. The intrinsic coregionalization model assumes that the covariance between output componenets $p,q$ is $"cov"(f_p(z), f_q(z')) = B_(p q) k(z,z')$ with some learned coregionalization matrix $B$ @ICM. This could be implemented such that $B$ is just one more Kronecker factor in the inference algorithm. Hence, it would make for a very natural multioutput extension of the existing model which could be used for modelling systems of #acrpl("PDE").

Another idea is to condition the functionals just on the subspace $XX$ such that they hold for all parameters, either by conditioning on the functionals first and then conditioning on the data using the posterior kernel on $XX$, or by conditioning on the data as usual and updating $k_XX (X_"cond", X_"cond")$ with a low-rank Cholesky downdate. The advantage of this would be that the functional informs the prediction of every parameter without making $k(cal(L),cal(L)) = k_PP (P_"test", P_"test") times.o k_XX (cal(L),cal(L))$ explicit. This would become very advantageous when also pursuing the split $k_XX = k_TT k_SS$. Here, it would be possible to apply conditions that only depend on one variable, such as for example boundary conditions, which are independent from $t$, directly on $k_SS$. Thereby they would hold for all $t$, not just a finite grid of conditioning points, and would require only one real-valued functional. The condition could be applied with a rank-one Cholesky downdate. In summary, this would allow more incorporated information with a small $k(cal(L),cal(L))$ in specific cases.

In line with the idea of enforcing constraints not just at finite collocation points is also a possible extension to condition on finite volumes of #acr("PDE") information, as demonstrated by #cite(<FVM>, form: "prose"). This has been shown to improve on collocation-based #acr("PDE") conditioning as implemented in this work.

These are interesting ideas to pursue to make the implementation of the proposed #acr("PIGO") model more complete and and flexible. Though also in its current form, it would be interesting to see more applications where the proposed model is useful for learning efficient and accurate surrogate models.
#pagebreak()

#text([Used AI programs], weight: "bold", fill: TUdark, 14pt)

For support in software development, the models ``` Qwen3.6-35B-A3B``` and ``` DeepSeek-V4.1-Flash-1017``` provided by LocalLLM have been used. Occasionally, ``` GPT-6 Luna``` has been used when improved mathematical reasoning was required.

#v(-6em)
#bibliography("./references.bib")
