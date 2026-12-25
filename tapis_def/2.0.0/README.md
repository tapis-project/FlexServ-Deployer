# FlexServ 2.0 job

The app starts the Gateway and a worker on each allocated node. Choose an execution
system, allocation and queue when submitting the job. The ZIP URL names the planned
2.0.0 release. A site administrator first installs that release and approves the
six signed packs, including `io.flexserv.backend`.

TODO(owner) Confirm the shared installation root, TLS certificate provisioning
and the engine paths and port range in the site catalog. Select `Vista` or
`Stampede3` in `FLEXSERV_SYSTEM_ID` to match the target system.

HTTPS is the default. The job fails if the public certificate is unavailable.
Internal mutual TLS stays enabled. Open the URL in the private file
`flexserv-job.*/flexserv_access_info.txt` and use the token to sign in.
The file also contains the admin secret. Keep it private and out of archives.

Use the browser to deploy a model in 2.0. The optional `decisions` input stages
`decisions.json`. That input and `FLEXSERV_DECISIONS_FILE`, `FLEXSERV_MODEL_ID`
and `FLEXSERV_BACKEND` are reserved for unattended starts in 2.1. No job option
can authorize a model's own code.

The local schema in `app.schema.json` checks the fields this release uses.
The release tests run that check and simulate job startup offline. A site
operator must still verify acceptance by the installed Tapis Apps version.
