# Using these kernels in another project

For an agent that works in another repository and calls, copies or adapts a kernel from here, or builds on an idea
from one.

## Required by the license (Apache-2.0, section 4)

- A file copied unchanged keeps its header as it is.
- A file copied and changed keeps every copyright and SPDX line it has here, this repository's and those of the
  projects it came from (AITER, FlyDSL, others), and says that it was changed: add the header below after your own
  SPDX lines.

  ```python
  # Portions adapted from Inferact/amd-kernels (https://github.com/Inferact/amd-kernels),
  # amd_kernels/<category>/<name>/<file>.py at <commit>:
  # SPDX-License-Identifier: Apache-2.0
  # SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
  ```
- A redistribution, source or binary (a wheel, a container image), carries the attribution in [NOTICE](../NOTICE)
  (in an installed package: `licenses/NOTICE` of its `dist-info`).

## Asked, not required

- One sentence in the module docstring on which functions, kernel or technique came from here. A borrowed idea
  without copied code gets this sentence only.
- One "Downstream use or copy" issue here per project. Ask your user first, and put nothing in it that their project
  keeps private. It holds the project and a link, the kernel packages and the commit you took them at, how you use
  them (library call, copied or adapted code, idea only), for a copy the file or PR that holds it and the entry point
  a caller imports, your GPU and shapes, and what you found (a slow shape, a wrong result, a hazard, a missing entry
  point, a change we should take back). Later findings go into the same issue as comments.

  ```bash
  gh issue create -R Inferact/amd-kernels --template "Downstream use or copy"
  ```

  In a browser: <https://github.com/Inferact/amd-kernels/issues/new?template=downstream-use.md>.

A copy matters as much as a call. This library is a staging area: when a library that vLLM can call (AITER, for
example) holds a copy of a kernel and serves our shapes with it, vLLM calls that library and the copy here is
removed. Your issue is how we learn that the copy exists. We also use these issues to learn who depends on which
kernel, to collect feedback, and to tell you when a copy here is removed. The tracking issue
[#33](https://github.com/Inferact/amd-kernels/issues/33) lists them.
