```bash
docker build -t aurickd/citygs .
```

```bash
docker run -it --rm --gpus all \
  --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  --name city_gs_container \
  -v /datasets/aurickd/colmap:/app/data \
  -v /datasets/aurickd/output/CityGS:/app/output \
  aurickd/citygs:latest
```
