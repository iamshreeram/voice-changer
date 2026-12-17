## VC Client for Docker

[English](./README_en.md) [Korean](./README_ko.md)

## Build

From the root of the repository folder

```
npm run build:docker:vcclient
```

## Run

From the root of the repository folder

```
bash start_docker.sh
```

Open it in a browser (Chrome only) to see the screen.

## RUN with options

If you do not use the GPU,

```
USE_GPU=off bash start_docker.sh
```

To change the port number,

```
EX_PORT=<port> bash start_docker.sh
```

To use a local image,

```
USE_LOCAL=on bash start_docker.sh
```

## Push to Repo (only for devs)

```
npm run push:docker:vcclient
```
