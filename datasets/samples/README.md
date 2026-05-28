# Sample images

Drop a few small JPG/PNG fire and smoke images here for quick manual testing.
The repo intentionally ships without binary samples — bring your own from a
public-domain source (e.g. Wikimedia Commons).

Once present, you can run:

```bash
python scripts/run_sample.py datasets/samples/your_image.jpg
```

Or against the running API:

```bash
curl -F "file=@datasets/samples/your_image.jpg" http://localhost:8000/detect
```
