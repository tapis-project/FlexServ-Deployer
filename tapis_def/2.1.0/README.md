# Start a model with the 2.1 job

Choose an execution system, queue and allocation with FlexServ 2.1 installed.
Confirm the site variables and certificate setup described in the
[2.0 job guide](../2.0.0/README.md). The ZIP URL names the planned 2.1.0 release.

- Set only `FLEXSERV_MODEL_ID` to a model name such as `org/model` or
  `org/model@revision` for automatic deployment. The default engine choice
  is `auto`. Set `FLEXSERV_BACKEND` to `vllm` or `sglang` to choose one.
- To replay saved decisions, attach the `decisions` file and set
  `FLEXSERV_DECISIONS_FILE` to `decisions.json`. The file can contain YAML
  or JSON. Its contents take precedence over both other parameters.
  Relative paths resolve in the original job working directory.
- Leave the model and file parameters empty to open the browser flow.

The Gateway uses the job's MCP principal as the deployment owner. Never put
access tokens in the model name or saved file. The private access file remains
in the job directory. A model requiring its own code needs a saved approval for
that exact commit. A job-wide flag cannot grant approval.
