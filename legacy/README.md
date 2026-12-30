# Earlier training experiments

The three training entry points and their local DiffSynth helpers remain together for existing runs. Use this directory as the working directory, in a separate environment with its own requirements. Any existing relative data, cache or environment paths need to resolve here. These scripts require the original training data or services. They are outside the inference package and have not been retrained as part of this cleanup.

The [March snapshot](https://github.com/somepago/synthos/tree/24be5b49388bd5d0018252aefe54bbfddbd39ab5) includes the original environment, metrics, viewers and every ablation with the original paths. From a full clone, open it alongside this checkout with the following command.

```sh
git worktree add --detach ../synthos-march 24be5b49388bd5d0018252aefe54bbfddbd39ab5
```
