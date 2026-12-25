# Gateway validates these shared contracts again before publishing any readiness.
{schema_version:1,job_id:$job,deployment_id:("slurm-"+$job),run_id:$run,runtime_dir:$runtime,
 tls_dir:($root+"/config/tls/"+$run+"/tls/"+$run),nodes_file:($runtime+"/nodes.txt"),run_not_after_utc:$until,
 packs:$packs,fcs_port:$port,fae_host:$fae,startup_timeout_seconds:$timeout,
 archive:{root:($root+"/artifacts/"+$run+"/reports")},mcp:{schema_version:1,operations:{},streams:{},callers:[{
 principal:$principal,token_env:"FCS_MCP_TOKEN",scopes:["mcp:read","mcp:call"],allowed_tools:$tools}]}}
