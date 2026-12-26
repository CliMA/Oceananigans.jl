```@raw html
---
# https://vitepress.dev/reference/default-theme-home-page
layout: home

hero:
  name: "Oceananigans.jl"
  tagline: "🌊 Fast and friendly ocean-flavored Julia software for simulating incompressible fluid dynamics in Cartesian and spherical shell domains on CPUs and GPUs."
  image:
    src: /logo.png
    alt: Oceananigans
  actions:
    - theme: brand
      text: Get Started
      link: /quick_start
    - theme: alt
      text: View on Github
      link: https://github.com/CliMA/Oceananigans.jl
    - theme: brand
      text: Gallery
      link: /gallery
---
```

Oceananigans is a fast, friendly, flexible software package for finite volume simulations of the nonhydrostatic
and hydrostatic Boussinesq equations on CPUs and GPUs.
It runs on GPUs (wow, [fast!](https://doi.org/10.1029/2024MS004465)), though we believe Oceananigans makes the biggest waves
with its ultra-flexible user interface that makes simple simulations easy, and complex, creative simulations possible.
Oceananigans development is community-driven with contributors from academia and industry -
see [jobs discussions](https://github.com/CliMA/Oceananigans.jl/discussions/categories/jobs) for developer and user opportunities!
Testing infrastructure is provided by [atdepth](https://www.atdepth.org) and the [Climate Modeling Alliance](https://clima.caltech.edu).

## Quick install

Oceananigans is a [registered Julia package](https://julialang.org/packages/). So to install it,

1. [Download Julia](https://julialang.org/downloads/).

1. Launch Julia and type


```julia
julia> using Pkg

julia> Pkg.add("Oceananigans")
```

!!! compat "Julia 1.10 or later is required"
    Oceananigans requires Julia 1.10 or later.

!!! info "Tested Julia versions"
    Oceananigans is currently tested on Julia 1.12.

If you're [new to Julia](https://docs.julialang.org/en/v1/manual/getting-started/) and its [wonderful `Pkg` manager](https://docs.julialang.org/en/v1/stdlib/Pkg/), the [Oceananigans wiki](https://github.com/CliMA/Oceananigans.jl/wiki) provides [more detailed installation instructions](https://github.com/CliMA/Oceananigans.jl/wiki/Installation-and-getting-started-with-Oceananigans).

## The Oceananigans "knowledge base"

It's _deep_ and includes:

* This documentation, which provides
    * example Oceananigans scripts,
    * tutorials that describe key Oceananigans objects and functions,
    * explanations of Oceananigans finite-volume-based numerical methods,
    * details of the dynamical equations solved by Oceananigans models, and
    * a library documenting all user-facing Oceananigans objects and functions.
* [Discussions on the Oceananigans github](https://github.com/CliMA/Oceananigans.jl/discussions), covering topics like
    * ["Computational science"](https://github.com/CliMA/Oceananigans.jl/discussions/categories/computational-science), or how to science and set up numerical simulations in Oceananigans, and
    * ["Experimental features"](https://github.com/CliMA/Oceananigans.jl/discussions?discussions_q=experimental+features), which covers new and sparsely-documented features for those who like to live dangerously.

    If you've got a question or something to talk about, don't hesitate to [start a new discussion](https://github.com/CliMA/Oceananigans.jl/discussions/new?)!
* The [Oceananigans wiki](https://github.com/CliMA/Oceananigans.jl/wiki), which contains practical tips for [getting started with Julia](https://github.com/CliMA/Oceananigans.jl/wiki/Installation-and-getting-started-with-Oceananigans), [accessing and using GPUs](https://github.com/CliMA/Oceananigans.jl/wiki/Oceananigans-on-GPUs), and [productive workflows when using Oceananigans](https://github.com/CliMA/Oceananigans.jl/wiki/Productive-Oceananigans-workflows-and-Julia-environments).
* [Issues](https://github.com/CliMA/Oceananigans.jl/issues) and [pull requests](https://github.com/CliMA/Oceananigans.jl/pulls) also contain lots of information about problems we've found, solutions we're trying to implement, and dreams we're dreaming to make tomorrow better 🌈.

## Getting in touch

Whether you need help getting started with Oceananigans, found a bug, want Oceananigans to be more awesome, or just want to chat about computational oceanography, you've got a few options for getting in touch:

* [Start a discussion](https://github.com/CliMA/Oceananigans.jl/discussions). This is great for general questions about numerics, science, experimental or under-documented features, and for getting help setting up a neat new numerical experiment.
* [Open an issue](https://github.com/CliMA/Oceananigans.jl/issues). Issues are best if you think the Oceananigans source code needs attention: a bug, a sign error (😱), an important missing feature, or a typo in this documentation 👀.
* [Join the NumericalEarth slack](https://tally.so/r/OQPdEg) because we love to chat.

## Citing and otherwise spreading the word

If you use Oceananigans for your research, teaching, or fun 🤩, everyone in our community will be grateful
if you credit Oceananigans by name.

The community has published a number of articles describing the development of Oceananigans,
including a recent [preprint to appear in the Journal of Advances in Modeling Earth Systems](https://doi.org/10.48550/arXiv.2502.14148) that presents an overview of all the things that make Oceananigans unique:

> "High-level, efficient ocean modeling at all scales with Oceananigans"
>
> by Gregory L. Wagner, Simone Silvestri, Navid C. Constantinou, Ali Ramadhan, Jean-Michel Campin,
> Chris Hill, Tomas Chor, Jago Strong-Wright, Xin Kai Lee, Francis Poulin, Andre Souza, Keaton J. Burns,
> Siddhartha Bishnu, John Marshall, and Raffaele Ferrari
>
> to appear in the Journal of Advances in Modeling Earth Systems, arXiv:[2502.14148](https://doi.org/10.48550/arXiv.2502.14148)

Please cite this 👆 overview paper if you use Oceananigans in published work.

We've also submitted a number of model development papers. Please cite these if you use
the features they describe! Also, if you have developed a new feature in Oceananigans and describe it in a paper, make sure to open a pull request to add it to this list:

* **Lee et al. (2026), ["NORi: An ML-augmented ocean boundary layer parameterization"](https://doi.org/10.1029/2025MS005667).**

  *This paper describes the development of NORi, a machine-learning-augmented parameterization for ocean boundary layer mixing,
  trained and validated using large eddy simulations with Oceananigans and tested in a centennial double-gyre simulation.*

* **Silvestri et al. (2026), ["A conservative Runge-Kutta framework for non-linear free-surface ocean models"](https://doi.org/10.22541/essoar.15013755/v1).**

  *This paper describes the development of a Runge-Kutta timestepping scheme for the `HydrostaticFreeSurfaceModel`.*

* **Moses et al. (2026), ["DJ4Earth: Differentiable, and performance-portable Earth system modeling via program transformations"](https://doi.org/10.1029/2025MS005615).**

  *This paper describes the development and advantages of a strategy that leverages Enzyme.jl and Reactant.jl for building differentiable Oceananigans workflows.*

* **Silvestri et al. (2025), ["A new WENO-Based momentum advection scheme for simulations of ocean mesoscale turbulence"](https://doi.org/10.1029/2023MS004130).**

  *This paper describes the development of `WENOVectorInvariant()` advection scheme, which can be used as the
  `momentum_advection` scheme for `HydrostaticFreeSurfaceModel`.*

* **Silvestri et al. (2025), ["A GPU-based ocean dynamic core for routine mesoscale-resolving climate simulations"](https://doi.org/10.1029/2024MS004465).**

  *This paper describes the optimization of the `HydrostaticFreeSurfaceModel` algorithm, including the implementation
  of a new `SplitExplicitFreeSurface` algorithm for `Distributed` architectures for multiple GPUs. As a result of this work,
  global simulations with O(10 km) grid spacing can be run on 16-20 nodes, achieving 10 simulated years per day (SYPD).*

* **Wagner et al. (2025), ["Formulation and calibration of CATKE, a one-equation parameterization for microscale ocean mixing"](https://doi.org/10.1029/2024MS004522).**

  *This paper describes the development of `CATKEVerticalDiffusivity()`, including how it was automatically calibrated to
  a suite of 35 large eddy simulations (also run with Oceananigans). It additionally features solutions from `TKEDissipationVerticalDiffusivity` (also known as "k-epsilon").*

* **Ramadhan et al. (2020), ["Oceananigans.jl: Fast and friendly geophysical fluid dynamics on GPUs"](https://doi.org/10.21105/joss.02018).**

  *This Journal of Open Source Software article describes an early version of Oceananigans' `NonhydrostaticModel`.*

## Publications using Oceananigans

If you have work using Oceananigans that you would like to have listed here, please open a pull request to add it or let us know!

1. Uchida, T., Deremble, B., Constantinou, N. C., Lo Piccolo, A., Silvestri, S., and Zolina, O. G. (2026). [Effect of thickness-weighted average on wavenumber spectra of mesoscale eddy variability](https://doi.org/10.31223/X5X25C), _EarthArXiv preprint_. DOI: [10.31223/X5X25C](https://doi.org/10.31223/X5X25C)

2. Ostiguy, J., Stokes, I., Peacock, T., and Musgrave, R. (2026). [Vertical mixing matters for marine carbon dioxide removal: Insights from 1D model simulations of ocean alkalinity enhancement](https://doi.org/10.70212/cdrxiv.2026607.v1), _CDRXIV preprint_. DOI: [10.70212/cdrxiv.2026607.v1](https://doi.org/10.70212/cdrxiv.2026607.v1)

3. Zhou, X., Taylor, J. R., and Caulfield, C. P. (2026). [Lagrangian inference of turbulent diffusivity in stratified shear flows](https://doi.org/10.1017/jfm.2026.12115), _Journal of Fluid Mechanics_, **1047**, A29. DOI: [10.1017/jfm.2026.12115](https://doi.org/10.1017/jfm.2026.12115)

4. Liu, J. and Taylor, J. R. (2026). [Towards an improved anisotropic minimum-dissipation model: applications for large-eddy simulations of convection- and wind-driven mixing in the oceanic surface boundary layer](https://doi.org/10.31223/X5HN78), _EarthArXiv preprint_. DOI: [10.31223/X5HN78](https://doi.org/10.31223/X5HN78)

5. Whitley, V., Wenegrat, J. O., and Thomas, L. N. (2026). [Submesoscale dynamics of dense overflows. Part II: Near-inertial wave trapping and reflection](https://doi.org/10.31223/X5BC09), _EarthArXiv preprint_. DOI: [10.31223/X5BC09](https://doi.org/10.31223/X5BC09)

6. Whitley, V., Wenegrat, J. O., and Thomas, L. N. (2026). [Submesoscale dynamics of dense overflows. Part I: Potential vorticity fluxes and symmetric instability](https://doi.org/10.31223/X5G527), _EarthArXiv preprint_. DOI: [10.31223/X5G527](https://doi.org/10.31223/X5G527)

7. Xu, X., Campbell, S. A., and Poulin, F. J. (2026). [Turing instability of a closed nutrient-phytoplankton-zooplankton-detritus model](https://doi.org/10.48550/arXiv.2611.10221), _arXiv preprint_, arXiv:2611.10221. DOI: [10.48550/arXiv.2611.10221](https://doi.org/10.48550/arXiv.2611.10221)

8. Ma, Y., Holland, P. R., Zhao, K. X., Nash, J. D., Dutrieux, P., Schmidt, C., and Taylor, J. R. (2026). [Transition from buoyancy-driven to shear-driven melting in a buoyant plume at a vertical ice face](https://doi.org/10.31223/X5BJ82), _EarthArXiv preprint_. DOI: [10.31223/X5BJ82](https://doi.org/10.31223/X5BJ82)

9. Haine, T. W. N. (2026). [On robust diagnostic planetary geostrophy](https://doi.org/10.22541/essoar.15011616/v1), _ESS Open Archive_. DOI: [10.22541/essoar.15011616/v1](https://doi.org/10.22541/essoar.15011616/v1)

10. Kang, W. and Zhang, Y. (2026). [Subsurface ocean salinity and dissipation rate inferred from Enceladus ice shell morphology](https://doi.org/10.1029/2026JE009809), _Journal of Geophysical Research: Planets_, **131(11)**, e2026JE009809. DOI: [10.1029/2026JE009809](https://doi.org/10.1029/2026JE009809)

11. Liu, C.-L. and Yang, A. J. K. (2026). [Settling-driven Rayleigh–Taylor instability in a pre-existing turbulent field](https://doi.org/10.31223/X5JJ8X), _EarthArXiv preprint_. DOI: [10.31223/X5JJ8X](https://doi.org/10.31223/X5JJ8X)

12. Kalathoor, S. P. (2026). [Sampling limits on recovering finite-depth double-diffusive interface structure from hydrographic profiles](https://doi.org/10.21203/rs.3.rs-11118018/v1), preprint (Version 1), available at Research Square. DOI: [10.21203/rs.3.rs-11118018/v1](https://doi.org/10.21203/rs.3.rs-11118018/v1)

13. Zheng, Z., Wenegrat, J. O., Fox-Kemper, B., Chor, T., and Brett, G. J. (2026). [Submesoscale frontogenesis drives strong finescale tracer subduction](https://doi.org/10.1029/2026JC024594), _Journal of Geophysical Research: Oceans_, **131(10)**, e2026JC024594. DOI: [10.1029/2026JC024594](https://doi.org/10.1029/2026JC024594)

14. Baker, L. E. (2026). [Online and offline Lagrangian filtering with PDEs: Theoretical framework and implementation in OceananigansLagrangianFilter.jl](https://doi.org/10.22541/essoar.15010660/v1), _ESS Open Archive_. DOI: [10.22541/essoar.15010660/v1](https://doi.org/10.22541/essoar.15010660/v1)

15. Parfenyev, V. and Vergeles, S. (2026). [Wave-driven geostrophic vortices in rotating turbulence](https://doi.org/10.1063/5.0364172), _Physics of Fluids_, **38(12)**, 125133. DOI: [10.1063/5.0364172](https://doi.org/10.1063/5.0364172)

16. Sjur, A. L. P., Isachsen, P. E., Nilsson, J., and Allen, S. E. (2026). [Nonlinear dynamics of time-variable slope circulation](https://doi.org/10.5194/os-22-3055-2026), _Ocean Science_, **22**, 3055–3078. DOI: [10.5194/os-22-3055-2026](https://doi.org/10.5194/os-22-3055-2026)

17. Souza, A. N., Silvestri, S., Deck, K., Bischoff, T., Flierl, G. R., and Ferrari, R. (2026). [A generative AI framework for inferring consistent ocean statistics at depth using sea surface data](https://doi.org/10.1175/JPO-D-25-0093.1), _Journal of Physical Oceanography_, **56(11)**, 2643–2658. DOI: [10.1175/JPO-D-25-0093.1](https://doi.org/10.1175/JPO-D-25-0093.1)

18. Bouckley, E. R., Lewin, S. F., and Lefauve, A. (2026). [Early onset of secondary shear instability in Kelvin–Helmholtz braids at high Reynolds number](https://doi.org/10.1017/jfm.2026.12012), _Journal of Fluid Mechanics_, **1043**, R2. DOI: [10.1017/jfm.2026.12012](https://doi.org/10.1017/jfm.2026.12012)

19. Huang, X. (2026). [Statistical turbulence and high-fidelity disturbance fields for quadrotor flight control](https://doi.org/10.48550/arXiv.2610.06874), _arXiv preprint_, arXiv:2610.06874. DOI: [10.48550/arXiv.2610.06874](https://doi.org/10.48550/arXiv.2610.06874)

20. Gui, W., Bhadouriya, A., Vreugdenhil, C. A., and Gayen, B. (2026). [The impact of fronts and eddies under various melt conditions on Antarctic ice shelves](https://doi.org/10.1029/2026GL123024), _Geophysical Research Letters_, **53(17)**, e2026GL123024. DOI: [10.1029/2026GL123024](https://doi.org/10.1029/2026GL123024)

21. Liu, F. and Zemskova, V. E. (2026). [Nondimensional parameter regimes of Arctic ice keel-ocean flow interactions and internal wave drag](https://doi.org/10.5194/tc-20-4721-2026), _The Cryosphere_, **20**, 4721–4746. DOI: [10.5194/tc-20-4721-2026](https://doi.org/10.5194/tc-20-4721-2026)

22. Li, X., Klingbeil, K., and Burchard, H. (2026). [Introducing the coincidence index: A novel diagnostic and production-based framework for water body interaction analysis and its application to study the interaction of river plumes](https://doi.org/10.1029/2026MS005737), _Journal of Advances in Modeling Earth Systems_, **18(8)**, e2026MS005737. DOI: [10.1029/2026MS005737](https://doi.org/10.1029/2026MS005737)

23. Liang, H., Zakem, E. J., Lauderdale, J. M., and Ferrari, R. (2026). [Beyond the Martin curve: A mechanistic yet simple model for dynamic ocean particulate organic carbon fluxes](https://doi.org/10.1029/2026GB009184), _Global Biogeochemical Cycles_, **40(8)**, e2026GB009184. DOI: [10.1029/2026GB009184](https://doi.org/10.1029/2026GB009184)

24. Garraway, C. A. J. (2026). [Evaluating the potential of macroalgal cultivation & intentional biomass sinking as an mCDR strategy in the Northeastern United States: A case study for Point Judith, Rhode Island](https://doi.org/10.17760/d20869480), _Master's thesis_, Northeastern University. DOI: [10.17760/d20869480](https://doi.org/10.17760/d20869480)

25. Wu, W. (2026). [Ageostrophic velocities of curved ocean fronts](https://doi.org/10.1029/2025JC023961), _Journal of Geophysical Research: Oceans_, **131(8)**, e2025JC023961. DOI: [10.1029/2025JC023961](https://doi.org/10.1029/2025JC023961)

26. Alexander, A., Piermattei, L., Assmy, P., Popp, A. L., Zhao, K., Valiente, N., Tallentire, G. D., Filhol, S., Schuler, T. V., Nanni, U., Kohler, J., Schmidt, L. S., Decaux, L., Cowie, G., Bailey, A., Noormets, R., Lefeuvre, P.-M., Earlie, C. S., Kruusmaa, M., and Hodson, A. (2026). [The impact of subglacial drainage system evolution and glacier lake outburst on Arctic fjord macronutrient dynamics](https://doi.org/10.1029/2023JG007969), _Journal of Geophysical Research: Biogeosciences_, **131(7)**, e2023JG007969. DOI: [10.1029/2023JG007969](https://doi.org/10.1029/2023JG007969)

27. Bisits, J. I., McDougall, T. J., and Zika, J. D. (2026). [Determining how nonlinearities in the equation of state affect diffusive interfaces in the ocean](https://doi.org/10.1017/jfm.2026.11889), _Journal of Fluid Mechanics_, **1040**, A33. DOI: [10.1017/jfm.2026.11889](https://doi.org/10.1017/jfm.2026.11889)

28. Lefauve, A., Bassett, C., Plotnick, D. S., Lavery, A. C., and Geyer, W. R. (2026). [The structure and lifecycle of stratified mixing by shear instabilities in continuously forced flows](https://doi.org/10.1029/2025JC023905), _Journal of Geophysical Research: Oceans_, **131(7)**, e2025JC023905. DOI: [10.1029/2025JC023905](https://doi.org/10.1029/2025JC023905)

29. Das, S. and Chatterjee, D. (2026). [Wind-stratification controls on energy pathways to mixed layer deepening by Langmuir circulation](https://doi.org/10.1063/5.0340765), _Physics of Fluids_, **38(7)**, 076602. DOI: [10.1063/5.0340765](https://doi.org/10.1063/5.0340765)

30. Kalathoor, S. P. (2026). [Route survival and spectral modification of finite-depth salt-finger plume forests under imposed mean shear](https://doi.org/10.48550/arXiv.2607.07012), _arXiv preprint_, arXiv:2607.07012. DOI: [10.48550/arXiv.2607.07012](https://doi.org/10.48550/arXiv.2607.07012)

31. Stenner, J., Harder, H., and Peitz, S. (2026). [Sparse sensor placement in multi-agent reinforcement learning control of Rayleigh-Bénard convection](https://doi.org/10.48550/arXiv.2606.30238), _arXiv preprint_, arXiv:2606.30238. DOI: [10.48550/arXiv.2606.30238](https://doi.org/10.48550/arXiv.2606.30238)

32. Kalathoor, S. P. (2026). [Interfacial spectral memory as a state variable for finite-depth salt-finger exchange](https://doi.org/10.48550/arXiv.2606.26045), _arXiv preprint_, arXiv:2606.26045. DOI: [10.48550/arXiv.2606.26045](https://doi.org/10.48550/arXiv.2606.26045)

33. Kalathoor, S. P. (2026). [Interfacial roughness spectra and finite-depth salt-finger mixing at a two-layer thermohaline interface](https://doi.org/10.48550/arXiv.2606.21131), _arXiv preprint_, arXiv:2606.21131. DOI: [10.48550/arXiv.2606.21131](https://doi.org/10.48550/arXiv.2606.21131)

34. Knudsen, L., Wenegrat, J., Hilditch, J., and Thomas, L. N. (2026). [Parametric subharmonic instability in the ocean bottom boundary layer](https://doi.org/10.48550/arXiv.2605.28555), _arXiv preprint_, arXiv:2605.28555. DOI: [10.48550/arXiv.2605.28555](https://doi.org/10.48550/arXiv.2605.28555)

35. Wu, W. (2026). [Vertical transport at curved ocean fronts](https://doi.org/10.1575/1912/73006), _PhD thesis_, Massachusetts Institute of Technology and Woods Hole Oceanographic Institution. DOI: [10.1575/1912/73006](https://doi.org/10.1575/1912/73006)

36. Nguyen, V. H. (2026). [Shoal bathymetry influence on offshore transport and mixing](https://doi.org/10.17615/n59p-f272), _Honors thesis_, The University of North Carolina at Chapel Hill. DOI: [10.17615/n59p-f272](https://doi.org/10.17615/n59p-f272)

37. Atkinson, E. and Grisouard, N. (2026). [Formation and arrest of a surface density front via strain-driven frontogenesis](https://doi.org/10.1029/2025GL119220), _Geophysical Research Letters_, **53(12)**, e2025GL119220. DOI: [10.1029/2025GL119220](https://doi.org/10.1029/2025GL119220)

38. Moses, W. S., Cheng, G., Churavy, V., Gelbrecht, M., Klöwer, M., Kump, J., Morlighem, M., Williamson, S., Apte, D., Berg, P., Giordano, M., Hill, C., Loose, N., Montoison, A., Narayanan, S. H. K., Pal, A., Schanen, M., Silvestri, S., Wagner, G. L., Heimbach, P. (2026) [DJ4Earth: Differentiable, and performance-portable Earth system modeling via program transformations](https://doi.org/10.1029/2025MS005615), _Journal of Advances in Modeling Earth Systems_, **18(5)**, e2025MS005615. DOI: [10.1029/2025MS005615](https://doi.org/10.1029/2025MS005615)

39. Taghipour Anvari, S., Samaroo, J., Raayai Ardakani, M., and Kaeli, D. R. (2026). [DaggerFFT: A distributed FFT framework using task scheduling in Julia](https://doi.org/10.1109/IPDPS65963.2026.00094), _2026 IEEE International Parallel and Distributed Processing Symposium (IPDPS)_, 1120–1133. DOI: [10.1109/IPDPS65963.2026.00094](https://doi.org/10.1109/IPDPS65963.2026.00094)

40. Wenegrat, J. O., Chor, T., and Barkan, R. (2026). [Coarse-grained local available potential energy](https://doi.org/10.48550/arXiv.2605.15879), _arXiv preprint_, arXiv:2605.15879. DOI: [10.48550/arXiv.2605.15879](https://doi.org/10.48550/arXiv.2605.15879)

41. Chor, T., Wenegrat, J., and Wagner, G. L. (2026). [Turbulent mixing and dissipation around rough seamounts](https://doi.org/10.1029/2025GL121312), _Geophysical Research Letters_, **53(8)**, e2025GL121312. DOI: [10.1029/2025GL121312](https://doi.org/10.1029/2025GL121312)

42. Plotzki, T. and Peitz, S. (2026). [Koopman-based surrogate modeling for reinforcement-learning-control of Rayleigh-Bénard convection](https://doi.org/10.48550/arXiv.2603.28074), _arXiv preprint_, arXiv:2603.28074. DOI: [10.48550/arXiv.2603.28074](https://doi.org/10.48550/arXiv.2603.28074)

43. Aladrah, N. (2026). [Extending Oceananigans.jl ocean model toward regional applications: Evaluation and implementation of radiative open boundary schemes](https://iris.sissa.it/handle/20.500.11767/151772), _Master's thesis_, Master in High Performance Computing, SISSA/ICTP.

44. Zhao, K. X., Chor., T., Skyllingstad, E., Nash, J., Rosevear, M. G., McConnochie, C. (2026). [Direct numerical simulations of ice-ocean boundary turbulence](https://doi.org/10.48550/arXiv.2603.19542), _arXiv preprint_, arXiv:2603.19542. DOI: [10.48550/arXiv.2603.19542](https://doi.org/10.48550/arXiv.2603.19542)

45. Wang, S., Kang, W., and Li, C. (2026). [A tug-of-war between baroclinic eddies and convection: implications for icy moon oceans](https://doi.org/10.48550/arXiv.2603.17185), _arXiv preprint_, arXiv:2603.17185. DOI: [10.48550/arXiv.2603.17185](https://doi.org/10.48550/arXiv.2603.17185)

46. De Abreu, S. and Timmermans, M.-L. (2026). [Mixed-layer deepening and internal wave generation under sea ice in free drift](https://doi.org/10.1175/JPO-D-25-0165.1), _Journal of Physical Oceanography_, **56(4)**, 823-837. DOI: [10.1175/JPO-D-25-0165.1](https://doi.org/10.1175/JPO-D-25-0165.1)

47. Markmann, T., Straat, M., Peitz, S., and Hammer, B. (2026). [Fourier neural operators as data-driven surrogates for two- and three-dimensional Rayleigh–Bénard convection](https://doi.org/10.1016/j.neucom.2026.133201), _Neurocomputing_, **679**, 133201. DOI: [10.1016/j.neucom.2026.133201](https://doi.org/10.1016/j.neucom.2026.133201)

48. Yakushev, E., Berezina, A., Yakubov, S., Novikov, M., Ghaffari, P., Dzhurova, B., Hristova, O., Vogt, R., and Ranneklev, S. (2026). [Model-based analysis of seasonal hypoxia: The Varna Lake–Bay case study](https://doi.org/10.1016/j.ecolmodel.2026.111535), _Ecological Modelling_, **515**, 111535. DOI: [10.1016/j.ecolmodel.2026.111535](https://doi.org/10.1016/j.ecolmodel.2026.111535)

49. Gupta, M., Thompon, A. F., and Klein P. (2026). [Energetics of the upper‐ocean under sea ice: Frictional dissipation versus baroclinic production](https://doi.org/10.1029/2025JC023026), _Journal of Geophysical Research: Oceans_, **131(2)**, e2025JC023026. DOI: [10.1029/2025JC023026](https://doi.org/10.1029/2025JC023026)

50. Yuan, Q., Wang, S., Wang, B., Jing, R., and Chen, B. (2026). [The influence of wave steepness and age on wake dynamics and power performance of offshore wind farms](https://doi.org/10.1016/j.apenergy.2025.127147), _Applied Energy_, **404**, 127147. DOI: [10.1016/j.apenergy.2025.127147](https://doi.org/10.1016/j.apenergy.2025.127147)

51. Pan, W. and Li, Q. (2026). [Transient response of Langmuir turbulence to abrupt onset of surface heating](https://doi.org/10.1103/jjdt-zp9n), _Physical Review Fluids_, **11**, 024606. DOI: [10.1103/jjdt-zp9n](https://doi.org/10.1103/jjdt-zp9n)

52. Li, Q. (2026). [Large eddy simulations of stabilizing effects induced by opposing Eulerian shear and Stokes drift shear in an idealized ocean surface boundary layer](https://doi.org/10.1175/JPO-D-25-0077.1), _Journal of Physical Oceanography_, **56(4)**, 855–871. DOI: [10.1175/JPO-D-25-0077.1](https://doi.org/10.1175/JPO-D-25-0077.1)

53. Peng. S., Silvestri, S., and Bodner, A. (2026). [Submesoscale and boundary layer turbulence under mesoscale forcing in the upper ocean](https://doi.org/10.48550/arXiv.2601.10441), _arXiv preprint_, arXiv:2601.10441. DOI: [10.48550/arXiv.2601.10441](https://doi.org/10.48550/arXiv.2601.10441)

54. Wang, S., Kang, W., Zhang, Y., and Marshall, J. (2026). [Evolution of a point plume in a rotating unstratified fluid overlain by a stratified layer: scaling and implications for icy satellites](https://doi.org/10.1029/2026JE009649), _Journal of Geophysical Research: Planets_, **131(7)**, e2026JE009649. DOI: [10.1029/2026JE009649](https://doi.org/10.1029/2026JE009649)

55. Wei, Z., Li, Q., & Chen, B. (2026). [A direct assessment of Langmuir turbulence parameterizations in idealized coastal merging boundary layers](https://doi.org/10.1029/2025MS004993), _Journal of Advances in Modeling Earth Systems_, **18**, e2025MS004993. DOI:[10.1029/2025MS004993](https://doi.org/10.1029/2025MS004993)

56. Johnston, D. R., Shakespeare, C. J., and Constantinou, N. C. (2026) [Evaluating and improving wave and non-wave stress parametrisations for oceanic flows](https://doi.org/10.1175/JPO-D-25-0064.1), _Journal of Physical Oceanography_, **56(3)**, 643–664. DOI: [10.1175/JPO-D-25-0064.1](https://doi.org/10.1175/JPO-D-25-0064.1)

57. Allende, S., Couston, L.-A., Thalabard, S., and Favier, B. (2026). [Meltwater transport and mixing-layer growth near the ice–ocean interface](https://doi.org/10.1017/jfm.2026.11887), _Journal of Fluid Mechanics_, **1040**, A50. DOI: [10.1017/jfm.2026.11887](https://doi.org/10.1017/jfm.2026.11887)

58. Zhang, Y., Kang, W., and Marshall, J. (2026). [How does ice shell geometry shape ocean dynamics on icy moons?](https://doi.org/10.1029/2025JE009528), _Journal of Geophysical Research: Planets_, **131(7)**, e2025JE009528. DOI: [10.1029/2025JE009528](https://doi.org/10.1029/2025JE009528)

59. Wu, W., Middleton, L., Tarry, D. R., D'Asaro, E. A., and Mahadevan, A. (2025). [Curvature-induced subduction in a cyclonic eddy](https://doi.org/10.1175/JPO-D-25-0063.1), _Journal of Physical Oceanography_, **55(12)**, 2313–2334. DOI: [10.1175/JPO-D-25-0063.1](https://doi.org/10.1175/JPO-D-25-0063.1)

60. Huang, J., Chamecki, M., Li, Q., and Chen, B. (2025). [The role of longitudinal alignment between surface and bottom forcing on the full-column turbulence mixing in the coastal ocean](https://doi.org/10.1016/j.ocemod.2025.102637), _Ocean Modelling_, **199**, 102637. DOI: [10.1016/j.ocemod.2025.102637](https://doi.org/10.1016/j.ocemod.2025.102637)

61. Zheng, Z., Wenegrat, J. O., Fox-Kemper, B., and Brett, G. J. (2025). [Wind-catalyzed energy exchanges between fronts and boundary layer turbulence](https://doi.org/10.1175/JPO-D-24-0243.1), _Journal of Physical Oceanography_, **55(9)**, 1591–1606. DOI: [10.1175/JPO-D-24-0243.1](https://doi.org/10.1175/JPO-D-24-0243.1)

62. Rogers, M. and Rypina, I. I. (2025). [Dynamics of inertial particles in flows with stochasticity](https://doi.org/10.1175/JPO-D-24-0117.1), _Journal of Physical Oceanography_, **55(7)**, 831–846. DOI: [10.1175/JPO-D-24-0117.1](https://doi.org/10.1175/JPO-D-24-0117.1)

63. Shu, R., Gou, R., Pennelly, C., Deng, Y., Wu, L., Xiao, K., Huang, Y., and Myers, P. G. (2025). [Impact of downwelling-favorable winds on eddy formation in the West Greenland current](https://doi.org/10.1175/JPO-D-24-0053.1), _Journal of Physical Oceanography_, **55(2)**, 191–201. DOI: [10.1175/JPO-D-24-0053.1](https://doi.org/10.1175/JPO-D-24-0053.1)

64. Zhang, Y., Bire, S., Wang, S., Nath, A., Ramadhan, A., Kang, W., and Marshall, J. (2025). [Long transit time from the seafloor to the ice shell on Enceladus](https://doi.org/10.1093/mnras/staf1008), _Monthly Notices of the Royal Astronomical Society_, **541(2)**, 859–871. DOI: [10.1093/mnras/staf1008](https://doi.org/10.1093/mnras/staf1008)

65. Liu, C.-L. and Drake, H. F. (2025). [Tidally-driven diapycnal upwelling in a rough sloping canyon](https://doi.org/10.31223/X5MJ28), _EarthArXiv preprint_. DOI: [10.31223/X5MJ28](https://doi.org/10.31223/X5MJ28)

66. Brenner, S., Thompson, A., and Gupta, M. (2025) [Patterns of sea ice floes shape ocean turbulence in the marginal ice zone](https://doi.org/10.21203/rs.3.rs-8099873/v1), preprint (Version 1), available at Research Square. DOI: [10.21203/rs.3.rs-8099873/v1](https://doi.org/10.21203/rs.3.rs-8099873/v1)

67. Falga, R., Shamekh, S., and Zanna, L. (2025). [Towards a unified data-driven boundary layer momentum flux parameterization for ocean and atmosphere](https://doi.org/10.48550/arXiv.2511.01766), _arXiv preprint_, arXiv:2511.01766. DOI: [10.48550/arXiv.2511.01766](https://doi.org/10.48550/arXiv.2511.01766)

68. Peng, S., Silvestri, S., and Bodner, A. (2025) [Capturing multiscale dynamics in the oceanic mixed layer. Part I: Hydrostatic simulations](https://doi.org/10.22541/au.174585712.26266872/v1), _Authorea_. DOI: [10.22541/au.174585712.26266872/v1](https://doi.org/10.22541/au.174585712.26266872/v1)

69. Zhou, X., Taylor, J. R., and Caulfield, C. P. (2025). [A Lagrangian view of mixing in stratified shear flows](https://doi.org/10.1017/jfm.2025.10626), _Journal of Fluid Mechanics_, **1021**, A31. DOI: [10.1017/jfm.2025.10626](https://doi.org/10.1017/jfm.2025.10626)

70. Shikanian, A. and Parfenyev, V. (2025). [The effects of no-slip boundaries and external force torque on two-dimensional turbulence in a square domain](https://doi.org/10.1063/5.0288507), _Physics of Fluids_, **37(9)**, 095127. DOI: [10.1063/5.0288507](https://doi.org/10.1063/5.0288507)

71. Vankevich, R. Y., Rodionov, А. А., Shpilev, N. N., and Chebotkova, V. V. (2025) [Modeling the origin and evolution of convective vortex structures on a slope. Numerical experiment](https://doi.org/10.59887/2073-6673.2025.18(4)-2), _Fundamental and Applied Hydrophysics_, **18(4)**, 20-27. (in Russian) DOI: [10.59887/2073-6673.2025.18(4)-2](https://doi.org/10.59887/2073-6673.2025.18(4)-2)

72. Vankevich, R. E., Isaev, A. V., and Ryabchenko, V. A. (2025) [On approaches to improving the description of North Sea water inflows in the general circulation models of the Baltic Sea](https://doi.org/10.59887/2073-6673.2025.18(3)-3), _Fundamental and Applied Hydrophysics_, **18(3)**, 37-52. (in Russian) DOI: [10.59887/2073-6673.2025.18(3)-3](https://doi.org/10.59887/2073-6673.2025.18(3)-3)

73. Bhadouriya, A., Gayen, B., Naveira Garabato, A., and Silvano, A. (2025) [Overshooting convection drives winter mixed layer under Antarctic sea ice](https://doi.org/10.21203/rs.3.rs-5932119/v1), preprint (Version 1), available at Research Square. DOI: [10.21203/rs.3.rs-5932119/v1](https://doi.org/10.21203/rs.3.rs-5932119/v1)

74. Wagner, G. L. and Constantinou, N. C. (2025) [Phenomenology of decaying turbulence beneath surface waves](https://doi.org/10.1017/jfm.2025.10649), _Journal of Fluid Mechanics_, **1020**, A51. DOI: [10.1017/jfm.2025.10649](https://doi.org/10.1017/jfm.2025.10649)

75. de la Calle, E. and García, C. (2025) [Evaluation of Juliana tool: A translator for Julia’s CUDA.jl code into KernelAbstraction.jl](https://doi.org/10.1016/j.future.2025.107813), _Future Generation Computer Systems_, **171**, 107813. DOI: [10.1016/j.future.2025.107813](https://doi.org/10.1016/j.future.2025.107813)

76. Wang S., Kang W., Zhang Y., and Marshall J. (2025) [The fate of rotating point plumes in an unstratified environment: from free growth to boundary interactions](https://doi.org/10.1017/jfm.2025.10533), _Journal of Fluid Mechanics_, **1018**, A19. DOI:[10.1017/jfm.2025.10533](https://doi.org/10.1017/jfm.2025.10533)

77. Bisits, J. I., Zika, J. D., and Sohail, T. (2025) [Cabbeling as a catalyst and driver of turbulent mixing](https://doi.org/10.1017/jfm.2025.349), _Journal of Fluid Mechanics_, **1011**, A17. DOI:[10.1017/jfm.2025.349](https://doi.org/10.1017/jfm.2025.349)

78. Whitley, V. and Wenegrat, J. O. (2025) [Breaking internal waves on sloping topography: connecting parcel displacements to overturn size, interior-boundary exchanges, and mixing](https://doi.org/10.1175/JPO-D-24-0052.1), _Journal of Physical Oceanography_, **55(6)**, 645-661. DOI: [10.1175/JPO-D-24-0052.1](https://doi.org/10.1175/JPO-D-24-0052.1)

79. Chor, T. and Wenegrat, J. (2025). [The turbulent dynamics of anticyclonic submesoscale headland wakes](https://doi.org/10.1175/JPO-D-24-0139.1), _Journal of Physical Oceanography_, **55(6)**, 737–759. DOI: [10.1175/JPO-D-24-0139.1](https://doi.org/10.1175/JPO-D-24-0139.1)

80. Silvestri, S., Wagner, G. L., Constantinou, N. C., Hill, C., Campin, J.-M., Souza, A., Bishnu, S., Churavy, V., Marshall, J., and Ferrari, R. (2025) [A GPU-based ocean dynamical core for routine mesoscale-resolving climate simulations](https://doi.org/10.1029/2024MS004465), _Journal of Advances in Modeling Earth Systems_, **16(7)**, e2024MS004465. DOI: [10.1029/2024MS004465](https://doi.org/10.1029/2024MS004465)

81. Wagner, G. L., Hillier, A., Constantinou, N. C., Silvestri, S., Souza, A., Burns, K., Hill, C., Campin, J.-M., Marshall, J., and Ferrari, R. (2025). [Formulation and calibration of CATKE, a one-equation parameterization for microscale ocean mixing](https://doi.org/10.1029/2024MS004522), _Journal of Advances in Modeling Earth Systems_, **16(7)**, e2024MS004522. DOI: [10.1029/2024MS004522](https://doi.org/10.1029/2024MS004522)

82. Allred, T., Li, X., Wiersdorf, A., Greenman, B., and Gopalakrishnan, G. (2025). [FlowFPX: Nimble tools for debugging floating-point exceptions](https://doi.org/10.21105/jcon.00148), _The Proceedings of the JuliaCon Conferences_, **7(67)**, 148. DOI: [10.21105/jcon.00148](https://doi.org/10.21105/jcon.00148)

83. Atkinson, E., McWilliams, J., and Grisouard, N. (2025) [Near-inertial echoes of ageostrophic instability in submesoscale filaments](https://doi.org/10.1017/jfm.2025.10348), _Journal of Fluid Mechanics_, **1015**, A17. DOI: [10.1017/jfm.2025.10348](https://doi.org/10.1017/jfm.2025.10348)

84. Middleton, L., Wu, W., Johnston, T. M. S., Tarry, D. R., Farrar, J. T., Poulain, P., Özgökmen, T., Shcherbina, A. Y., Pascual, A., McNeill, C. L., Belgacem, M., Berta, M., Abbott, K., Worden, A., Wittmers, F., Kinsella, A., Centurioni, L. R., Hormann, V., Cutolo, E., Tintoré, J., Ruiz, S., Casas, B., Cheslack, H. R., D'Asaro, E., and Mahadevan, A. (2025) [Observations of a splitting ocean cyclone resulting in subduction of surface waters](https://doi.org/10.1126/sciadv.adu3221), _Science Advances_, **11**, eadu3221. DOI: [10.1126/sciadv.adu3221](https://doi.org/10.1126/sciadv.adu3221)

85. Pružina, P., Zhou, Q., Middleton, L., and Taylor, J. R. (2025) [Layer formation in double-diffusive convection diagnosed in sorted buoyancy coordinates](https://doi.org/10.1017/jfm.2025.258), _Journal of Fluid Mechanics_, **1009**, R3. DOI: [10.1017/jfm.2025.258](https://doi.org/10.1017/jfm.2025.258)

86. Pružina, P. (2025) [A one-dimensional model of staircase formation in diffusive convection](https://doi.org/10.1017/jfm.2025.141), _Journal of Fluid Mechanics_, **1008**, A29. DOI: [10.1017/jfm.2025.141](https://doi.org/10.1017/jfm.2025.141)

87. Lee, A., Hutchings, J., Horvat, C., Tavri, A., and Pearson, B. (2025) [Impact of surface waves on mixing and circulation in a summertime lead](https://doi.org/10.5194/egusphere-2025-4239), _EGUsphere preprint_. DOI: [10.5194/egusphere-2025-4239](https://doi.org/10.5194/egusphere-2025-4239)

88. Fromme, F., Harder, H., Allen-Blanchette, C., and Peitz, S. (2025) [Surrogate modeling of 3D Rayleigh-Bénard convection with equivariant autoencoders](https://doi.org/10.48550/arXiv.2505.13569), _arXiv preprint_, arXiv:2505.13569. DOI: [10.48550/arXiv.2505.13569](https://doi.org/10.48550/arXiv.2505.13569)

89. Fan, X., Fox-Kemper, B., Suzuki, N., Li, Q., Marchesiello, P., Sullivan, P. P., and Hall, P. S. (2024) [Comparison of the Coastal and Regional Ocean COmmunity model (CROCO) and NCAR-LES in non-hydrostatic simulations](https://doi.org/10.5194/gmd-17-4095-2024), _Geoscientific Model Development_, **17**, 4095-4113. DOI: [10.5194/gmd-17-4095-2024](https://doi.org/10.5194/gmd-17-4095-2024)

90. Abbott, K. and Mahadevan, A. (2024). [Why is the monsoon coastal upwelling signal subdued in the Bay of Bengal?](https://doi.org/10.1029/2024JC022023), _Journal of Geophysical Research: Oceans_, **129**, e2024JC022023. DOI: [10.1029/2024JC022023](https://doi.org/10.1029/2024JC022023)

91. Bisits, J. I., Zika, J. D., and Evans, D. G. (2024) [Does cabbeling shape the thermohaline structure of high-latitude oceans?](https://doi.org/10.1175/JPO-D-24-0061.1), _Journal of Physical Oceanography_, **54(12)**, 2419–2430. DOI: [10.1175/JPO-D-24-0061.1](https://doi.org/10.1175/JPO-D-24-0061.1)

92. Strong-Wright, J. and Taylor, J. R. (2024) [A model of tidal flow and tracer release in a giant kelp forest](https://doi.org/10.1017/flo.2024.13), _Flow_, **4**, E21. DOI: [10.1017/flo.2024.13](https://doi.org/10.1017/flo.2024.13)

93. Silvestri, S., Wagner, G. L., Campin, J.-M., Constantinou, N. C., Hill, C., Souza, A., and Ferrari, R. (2024). [A new WENO-based momentum advection scheme for simulations of ocean mesoscale turbulence](https://doi.org/10.1029/2023MS004130), _Journal of Advances in Modeling Earth Systems_, **16(7)**, e2023MS004130. DOI: [10.1029/2023MS004130](https://doi.org/10.1029/2023MS004130)

94. Chen S., Strong-Wright J., and Taylor, J. R. (2024) [Modeling carbon dioxide removal via sinking of particulate organic carbon from macroalgae cultivation](https://doi.org/10.3389/fmars.2024.1359614), _Frontiers in Marine Science_, **11**, 1359614. DOI: [10.3389/fmars.2024.1359614](https://doi.org/10.3389/fmars.2024.1359614)

95. Gupta, M., Gürcan, E., and Thompson, A. F. (2024). [Eddy-induced dispersion of sea ice floes at the marginal ice zone](https://doi.org/10.1029/2023GL105656), _Geophysical Research Letters_, **51**, e2023GL105656. DOI: [10.1029/2023GL105656](https://doi.org/10.1029/2023GL105656)

96. Zhang, Y., Kang, W., and Marshall, J. (2024) [Ocean weather systems on icy moons, with application to Enceladus](https://doi.org/10.1126/sciadv.adn6857), _Science Advances_, **10**, eadn6857. DOI: [10.1126/sciadv.adn6857](https://doi.org/10.1126/sciadv.adn6857)

97. Wagner, G. L., Pizzo, N. E., Lenain, L., and Veron, F. (2023) [Transition to turbulence in wind-drift layers](https://doi.org/10.1017/jfm.2023.920), _Journal of Fluid Mechanics_, **976**, A8. DOI: [10.1017/jfm.2023.920](https://doi.org/10.1017/jfm.2023.920)

98. Jiménez-Urias, M. A. and Haine, T. W. N. (2023) [On the non-self-adjoint and multiscale character of passive scalar mixing under laminar advection](https://doi.org/10.1017/jfm.2023.748), _Journal of Fluid Mechanics_, **973**, A44. DOI: [10.1017/jfm.2023.748](https://doi.org/10.1017/jfm.2023.748)

99. Strong-Wright, J., Chen, S., Constantinou, N. C., Silvestri, S., Wagner, G. L., and Taylor, J. R. (2023). [OceanBioME.jl: A flexible environment for modelling the coupled interactions between ocean biogeochemistry and physics](https://doi.org/10.21105/joss.05669), _Journal of Open Source Software_, **90(8)**, 5669. DOI: [10.21105/joss.05669](https://doi.org/10.21105/joss.05669)

100. Bire, S., Mittal, T., Kang, W., Ramadhan, A., Tuckman, P., German, C. R., Thurnherr, A., and Marshall, J. (2023) [Divergent behavior of hydrothermal plumes in fresh versus salty icy ocean worlds](https://doi.org/10.1029/2023JE007740), _Journal of Geophysical Research: Planets_, **128**, e2023JE007740. DOI: [10.1029/2023JE007740](https://doi.org/10.1029/2023JE007740)

101. Ramadhan, A., Marshall, J. C., Souza, A. N., Lee, X. K., Piterbarg, U., Hillier, A., Wagner, G. L., Rackauckas, C., Hill, C., Campin, J.-M., and Ferrari, R. (2022). [Capturing missing physics in climate model parameterizations using neural differential equations](https://doi.org/10.1002/essoar.10512533.1), _ESS Open Archive_. DOI: [10.1002/essoar.10512533.1](https://doi.org/10.1002/essoar.10512533.1)

102. Gupta, M. and Thompson, A. F. (2022). [Regimes of sea-ice floe melt: Ice-ocean coupling at the submesoscales](https://doi.org/10.1029/2022JC018894), _Journal of Geophysical Research: Oceans_, **127**, e2022JC018894. DOI: [10.1029/2022JC018894](https://doi.org/10.1029/2022JC018894)

103. Simoes-Sousa, I. T., Tandon, A., Pereira, F., Lazaneo, C. Z., and Mahadevan, A. (2022). [Mixed layer eddies supply nutrients to enhance the spring phytoplankton bloom](https://doi.org/10.3389/fmars.2022.825027), _Frontiers in Marine Sciences_, **9**, 825027. DOI: [10.3389/fmars.2022.825027](https://doi.org/10.3389/fmars.2022.825027)

104. Chor, T., Wenegrat, J. O., and Taylor, J. (2022). [Insights into the mixing efficiency of submesoscale centrifugal-symmetric instabilities](https://doi.org/10.1175/JPO-D-21-0259.1), _Journal of Physical Oceanography_, **52(10)**, 2273-2287. DOI: [10.1175/JPO-D-21-0259.1](https://doi.org/10.1175/JPO-D-21-0259.1)

105. Bire, S., Kang, W., Ramadhan, A., Campin, J.-M., and Marshall, J. (2022). [Exploring ocean circulation on icy moons heated from below.](https://doi.org/10.1029/2021JE007025), _Journal of Geophysical Research: Planets_, **127**, e2021JE007025. DOI: [10.1029/2021JE007025](https://doi.org/10.1029/2021JE007025)

106. Rackauckas, C., Ma, Y., Martensen, J., Warner, C., Zubov, K., Supekar, R., Skinner, D., Ramadhan, A., and Edelman, A. (2021) [Universal differential equations for scientific machine learning](https://doi.org/10.48550/arXiv.2001.04385), _arXiv_, arXiv.2001.04385. DOI: [10.48550/arXiv.2001.04385](https://doi.org/10.48550/arXiv.2001.04385)

107. Coakley, S., Miles, T. N., Glenn, S., and Lim, H. S. (2021). [Observation–large eddy simulation comparison of ocean mixing under Typhoon Soulik (2018)](https://doi.org/10.23919/OCEANS44145.2021.9705670), _OCEANS 2021: San Diego – Porto, 2021_, pp. 1-7. DOI: [10.23919/OCEANS44145.2021.9705670](https://doi.org/10.23919/OCEANS44145.2021.9705670)

108. Arnscheidt, C. W., Marshall, J., Dutrieux, P., Rye, C. D., and Ramadhan, A. (2021). [On the settling depth of meltwater escaping from beneath Antarctic ice shelves](https://doi.org/10.1175/JPO-D-20-0286.1), _Journal of Physical Oceanography_, **51(7)**, 2257–2270. DOI: [10.1175/JPO-D-20-0286.1](https://doi.org/10.1175/JPO-D-20-0286.1)

109. Wagner, G. L., Chini, G. P., Ramadhan, A., Gallet, B., and Ferrari, R. (2021). [Near-inertial waves and turbulence driven by the growth of swell](https://doi.org/10.1175/JPO-D-20-0178.1), _Journal of Physical Oceanography_, **51(5)**, 1337-1351. DOI: [10.1175/JPO-D-20-0178.1](https://doi.org/10.1175/JPO-D-20-0178.1)

110. Buffett, B. A. (2021). [Conditions for turbulent Ekman layers in precessionally driven flow](https://doi.org/10.1093/gji/ggab088), _Geophysical Journal International_, **226(1)**, 56–65. DOI: [10.1093/gji/ggab088](https://doi.org/10.1093/gji/ggab088)

111. Bhamidipati, N., Souza, A. N., and Flierl, G. R. (2020). [Turbulent mixing of a passive scalar in the ocean mixed layer](https://doi.org/10.1016/j.ocemod.2020.101615), _Ocean Modelling_, **149**, 101615. DOI: [10.1016/j.ocemod.2020.101615](https://doi.org/10.1016/j.ocemod.2020.101615)

112. Souza, A. N., Wagner, G. L., Ramadhan, A., Allen, B., Churavy, V., Schloss, J., Campin, J. M., Hill, C., Edelman, A., Marshall, J., Flierl, G., and Ferrari, R. (2020). [Uncertainty quantification of ocean parameterizations: Application to the K‐Profile‐Parameterization for penetrative convection](https://doi.org/10.1029/2020MS002108), _Journal of Advances in Modeling Earth Systems_, **12**, e2020MS002108. DOI: [10.1029/2020MS002108](https://doi.org/10.1029/2020MS002108)
