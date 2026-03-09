# Datasets

Place your datasets under this folder.

## Suggested structure

```text
datasets/
  <dataset_name>/
    images/
    masks/
    train.txt
    val.txt
    test.txt
```

## Notes

- Keep large files out of git (see root `.gitignore`).
- Use consistent naming so that an `image` and its `mask` can be paired deterministically.
