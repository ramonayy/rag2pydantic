# Problem with Docker Compose

When trying to use docker compose, this error occurs:
````
Status 400: client version 1.24 is too old. Minimum supported API version is 1.44, please upgrade your client to a newer version
````
Either solve the problem as this:
In Docker Desktop, go to settings -> Docker Engine.
There you can add the "min-api-version": "1.24" line. Restart Docker and it should work again.
````
{
"builder": {
    "gc": {
      "defaultKeepStorage": "20GB",
      "enabled": true
    }
},
"experimental": false,
"min-api-version": "1.24"
}
````
https://youtrack.jetbrains.com/issue/IJPL-218014/Docker-integration-Status-400-client-version-1.24-is-too-old.-Minimum-supported-API-version-is-1.44-please-upgrade-your-client

or start the database via shell command:
```bash
docker run -d `
  --name postgres_for_rag `
  -p 5433:5432 `
  -v ${PWD}\data\pg:/var/lib/postgresql/data `
  -e POSTGRES_USER=meinuser `
  -e POSTGRES_PASSWORD=meinpass `
  -e POSTGRES_DB=meinedb `
  --restart always `
  pgvector/pgvector:pg17

```