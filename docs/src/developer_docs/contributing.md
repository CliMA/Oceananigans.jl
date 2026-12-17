# Contributors Guide

Thank you for considering contributions to Oceananigans! We hope this guide
helps you make a contribution.

Feel free to ask us questions and chat with us at any time about any topic at all
by:

* [Opening a GitHub issue](https://github.com/CliMA/Oceananigans.jl/issues/new)

* [Creating a GitHub discussion](https://github.com/CliMA/Oceananigans.jl/discussions/new)

* Sending a message to the [#oceananigans channel](https://julialang.slack.com/archives/C01D24C0CAH) on [Julia Slack](https://julialang.org/slack/).

## Creating issues

The simplest way to contribute to Oceananigans is to create or comment on issues and discussions.

The most useful bug reports:

* Provide an explicit code snippet -- not just a link -- that reproduces the bug in the latest tagged version of Oceananigans. This is sometimes called the ["minimal working example"](https://en.wikipedia.org/wiki/Minimal_working_example). Reducing bug-producing code to a minimal example can dramatically decrease the time it takes to resolve an issue.

* Paste the _entire_ error received when running the code snippet, even if it's unbelievably long.

* Use triple backticks (e.g., ````` ```some_code; and_some_more_code;``` `````) to enclose code snippets, and other [markdown formatting syntax](https://docs.github.com/en/get-started/writing-on-github/getting-started-with-writing-and-formatting-on-github/basic-writing-and-formatting-syntax) to make your issue easy and quick to read.

* Report the Oceananigans version, Julia version, machine (especially if using a GPU) and any other possibly useful details of the computational environment in which the bug was created.

Discussions are recommended for asking questions about (for example) the user interface, implementation details, science, and life in general.

## But I want to _code_!

* New users help write Oceananigans code and documentation by [forking the Oceananigans repository](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/working-with-forks), [using git](https://docs.github.com/get-started/using-git/about-git) to edit code and docs, and then creating a [pull request](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/proposing-changes-to-your-work-with-pull-requests/creating-a-pull-request-from-a-fork). Pull requests are reviewed by Oceananigans collaborators.

* A pull request can be merged once it is reviewed and approved by collaborators. If the pull request author has write access, they have the responsibility of merging their pull request. Otherwise, Oceananigans.jl collaborators will execute the merge with permission from the pull request author.

* Note: for small or minor changes (such as fixing a typo in documentation), the [GitHub editor](https://docs.github.com/en/repositories/working-with-files/managing-files/editing-files) is super useful for forking and opening a pull request with a single click.

* Write your code with love and care. In particular, conform to existing Oceananigans style and formatting conventions. For example, we love verbose and explicit variable names, use `TitleCase` for types, `snake_case` for objects, and always,put,spaces.after.commas,or.periods. For formatting decisions we loosely follow the [YASGuide](https://github.com/jrevels/YASGuide). It's worth few extra minutes of our time to leave future generations with well-written, readable code.

## What is a "collaborator" and how can I become one?

* Collaborators have permissions to review pull requests and status allows a contributor to review pull requests in addition to opening them. Collaborators can also create branches in the main Oceananigans repository.

* We ask that new contributors try their hand at forking Oceananigans, and opening and merging a pull request before requesting collaborator status.

## What's a good way to start developing Oceananigans?

* Tackle an existing issue. We keep a list of [good first issues](https://github.com/CLiMA/Oceananigans.jl/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
  that are self-contained and suitable for a newcomer to try and work on.

* Try to run Oceananigans and play around with it to simulate your favorite
  fluids and ocean physics. If you run into any problems or find it difficult
  to use or understand, please open an issue!

* Write up an example or tutorial on how to do something useful with
  Oceananigans, like how to set up a new physical configuration.

* Improve documentation or comments if you found something hard to use.

* Implement a new feature if you need it to use Oceananigans.

If you're interested in working on something, let us know by commenting on existing issues or
by opening a new issue. This is to make sure no one else is working on the same issue and so
we can help and guide you in case there is anything you need to know beforehand.

## Ground Rules

* Each pull request should consist of a logical collection of changes. You can
  include multiple bug fixes in a single pull request, but they should be related.
  For unrelated changes, please submit multiple pull requests.

* Do not commit changes to files that are irrelevant to your feature or bugfix
  (eg: `.gitignore`).

* Be willing to accept criticism and work on improving your code; we don't want
  to break other users' code, so care must be taken not to introduce bugs. We
  discuss pull requests and keep working on them until we believe we've done a
  good job.

* Be aware that the pull request review process is not immediate, and is
  generally proportional to the size of the pull request.

## Reporting a bug

The easiest way to get involved is to report issues you encounter when using
Oceananigans or by requesting something you think is missing.

* Head over to the [issues](https://github.com/CLiMA/Oceananigans.jl/issues) page.

* Search to see if your issue already exists or has even been solved previously.

* If you indeed have a new issue or request, click the "New Issue" button.

* Please be as specific as possible. Include the version of the code you were using, as
  well as what operating system you are running. The output of Julia's `versioninfo()`
  and `] status` is helpful to include. Try your best to include a complete, ["minimal working example"](https://en.wikipedia.org/wiki/Minimal_working_example) that reproduces the issue.

## Setting up your development environment

* Install [Julia](https://julialang.org/) on your system.

* Install `git` on your system if it is not already there (install XCode command line tools on
  a Mac or `git bash` on Windows).

* Login to your GitHub account and make a fork of the
  [Oceananigans repository](https://github.com/CLiMA/Oceananigans.jl) by
  clicking the "Fork" button.

* Clone your fork of the Oceananigans repository (in terminal on Mac/Linux or git shell/
  GUI on Windows) in the location you'd like to keep it.
  ```
  git clone https://github.com/your-user-name/Oceananigans.jl.git
  ```

* Navigate to that folder in the terminal or in Anaconda Prompt if you're on Windows.

* Connect your repository to the upstream (main project).
  ```
  git remote add oceananigans https://github.com/CLiMA/Oceananigans.jl.git
  ```

* Create the development environment by opening Julia via `julia --project` then
  typing in `] instantiate`. This will install all the dependencies in the Project.toml
  file. Your development environment is now ready!

* You can test to make sure Oceananigans works by typing in `] test`. (This is equivalent to
  `using Pkg; Pkg.test()`.) Doing so will run the default test suite (and this can take a while).
  The tests live in `test/<group>/<name>.jl` and are run in parallel by
  [ParallelTestRunner.jl](https://github.com/JuliaTesting/ParallelTestRunner.jl); a test is
  selected by a prefix of its `group/name`. For example, to run only `test/coriolis/coriolis.jl`:

  ```bash
  $ julia --project -e 'using Pkg; Pkg.test(; test_args=["coriolis/coriolis"])'
  ```

  To run all the unit tests, i.e. every file in `test/unit/`:

  ```bash
  $ julia --project -e 'using Pkg; Pkg.test(; test_args=["unit"])'
  ```

  The same selection is available through the `TEST_GROUP` environment variable
  (`TEST_GROUP=unit julia --project -e 'using Pkg; Pkg.test()'`). Other useful options are
  `--list` to print every test with its last measured duration, `--jobs=N` to choose the number
  of worker processes, `--verbose`, and `--quickfail`; see `Pkg.test(; test_args=["--help"])`.
  Every test file includes `test/setup/dependencies_for_runtests.jl`, so a single file can also be
  run directly with `julia --project=test test/coriolis/coriolis.jl`.

## Pull Requests

We follow the [ColPrac guide](https://github.com/SciML/ColPrac) for collaborative practices.
We ask that new contributors read that guide before submitting a pull request.

Changes and contributions should be made via GitHub pull requests against the ``main`` branch.

When you're done making changes, commit the changes you made. Chris Beams has written a
[guide](https://chris.beams.io/git-commit) on how to write good commit messages.

When you think your changes are ready to be merged into the main repository, push to your fork
and [submit a pull request](https://github.com/CLiMA/Oceananigans.jl/compare/).

**Working on your first Pull Request?** You can learn how from this _free_ video series
[How to Contribute to an Open Source Project on GitHub](https://egghead.io/courses/how-to-contribute-to-an-open-source-project-on-github), Aaron Meurer's [tutorial on the git workflow](https://www.asmeurer.com/git-workflow/), or the guide [“How to Contribute to Open Source"](https://opensource.guide/how-to-contribute/).

## Documentation

Now that you've made your awesome contribution, it's time to tell the world how to use it.
Writing documentation strings is really important to make sure others use your functionality
properly. Didn't write new functions? That's fine, but be sure that the documentation for
the code you touched is still in great shape. It is not uncommon to find some strange wording
or clarification that you can take care of while you are here.

You can preview how the Documentation will look like after merging by building the documentation
locally. From the main directory of your local repository call

```
julia --project=docs/ -e 'using Pkg; Pkg.develop(PackageSpec(path=pwd())); Pkg.instantiate()'
```

to instantiate the documentation environment and then

```
JULIA_DEBUG=Documenter julia --project=docs/ docs/make.jl
```

If the documentation build is successful, preview the generated VitePress site from the `docs`
directory:

```console
cd docs
npm install
npm run docs:dev
```

Open the local URL printed by VitePress (typically `http://localhost:5173/`). The development
server watches the generated documentation and refreshes the browser when it changes. The VitePress
output is generated under `docs/build/.documenter`, so `docs/build/index.html` is not the entry
point to open directly.

For a production-style preview, run `npm run docs:build` followed by `npm run docs:preview`, and
open the URL printed by VitePress. Providing the environment variable `JULIA_DEBUG=Documenter`
gives more information during the Julia documentation build and can help diagnose a potential
bug.

## Compiler annotations

In the source code we sometimes use compiler annotations like `@inline`/`@noinline`, or `@nospecialize` and `Base.@nospecializeinfer`, or `Base.@constprop`.
These should be used sparingly and with a clear understanding of what they do, and only when it is demonstrated that they give substantial compile-time, or run-time, speedup with no other significant drawbacks.
For example, it may be possible that the compiler spends a very long time trying to specialise for certain arguments of a function, for no runtime benefit, in that case `Base.@nospecializeinfer` + `@nospecialize` may be beneficial if benchmarks show that there are no regressions.

## Pre-commit hook

This project uses [pre-commit](https://pre-commit.com/) for ensuring some minimal formatting consistency in the codebase, in particular related to whitespace.

### Installing a pre-commit manager

You can install a "pre-commit manager" locally so that you can automatically ensure to adapt to the project style.
There are multiple pre-commit managers you can install, some alternatives are:

* the original [pre-commit](https://pre-commit.com/): follow the [instructions to install it](https://pre-commit.com/#install), and then move in the terminal inside the Oceananigans repository and run the command
  ```
  pre-commit install
  ```
  to install the hooks
* a new (and faster) manager called [prek](https://prek.j178.dev/): follow the [instructions to install it](https://prek.j178.dev/installation/), and then move in the terminal inside the Oceananigans repository and run the command
  ```
  prek install
  ```
  to install the hooks.

That's it!
After you install the pre-commit manager and the hooks for this repository, you don't have to do anything else manually: whenever you run `git commit` in this repository, the manager will automatically run the hooks and fix the possible issues.

!!! note
    If a pre-commit hooks detects an issue and automatically fixes it, the git commit actually fails.
    In that case you will have to `git add` the new changes and `git commit` again to make the commit successful.

## Credits

This contributor's guide is heavily based on the excellent [MetPy contributor's guide](https://github.com/Unidata/MetPy/blob/master/CONTRIBUTING.md).
