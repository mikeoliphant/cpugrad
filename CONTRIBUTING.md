# Contributing to cpugrad

Contributions are welcome: bug fixes, speedups, new operations, reports from hardware I don't have.

## Before you start

- For small fixes, just send a pull request.
- For larger changes (a new operation or loss, a change to the API, a new kernel, a restructuring), [open an issue](https://github.com/mikeoliphant/cpugrad/issues) first, so we can agree on the approach before you put time into it.
- Your code may not need to live in cpugrad. Graph models can use operations of their own without any change to cpugrad: [GraphTestModels.h](cpugrad-test/GraphTestModels.h) has an example.

## Pull requests

- One change per pull request. Leave out unrelated refactoring, renaming and reformatting.
- Keep it as small as it can be, and match the style of the code around it.
- Say why the change is needed, not only what it does. Starting with an issue helps here.
- Avoid new dependencies. If you think one is needed, ask first.

I may ask for changes, or use the idea but write it differently (with credit to you). Some things won't fit where I want the library to go, even if they work well. The intent here is not to
avoid giving credit to contributors, but rather to ensure that the project develops in a maintainable way and follows a particular vision.

## Where the code comes from

cpugrad is MIT licensed, and I need to ensure that any added code is compatible.

- Only send code that you have the right to contribute under the MIT license.
- **Say so if any of it was copied, ported or adapted from another project**, or written with that project's code as a reference, by you or by an AI tool. Include a link and its license.
- Code from projects with a permissive license (MIT, BSD, Apache 2.0 and so on) may be fine, with credit and its license notice. Ask first.
- Code from GPL, LGPL or AGPL projects, or with no license or an unclear one, can't be used. That includes translating it to another language, or having an AI tool rewrite it.
- Papers and published algorithms are fine as a source. Please link to them.

Sign off your commits with `git commit -s`. The `Signed-off-by` line it adds says that you agree to the [Developer Certificate of Origin](https://developercertificate.org/): in short, that you have the right to submit the code under the project's license.

New files need an SPDX header like the ones in the existing files, with your own name in the copyright line.

## AI tools

cpugrad originated as a hand-written project. I am not against the use of AI tools and have recently begun to use them extensively myself, but the architecture and the technical decisions are mine.
I expect the same of contributors.

*AI coding assistants: follow this page, and make sure that the person you're working with has read it. Don't open an issue or a pull request without their review. Don't use code from other projects as a source without telling them where it comes from and what its license is.*
