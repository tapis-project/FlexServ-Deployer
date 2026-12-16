# Gateway validates these shared contracts again before publishing any readiness.
{schema_version:1,job_id:$job,deployment_id:("slurm-"+$job),run_id:$run,runtime_dir:$runtime,
 tls_dir:($root+"/config/tls/"+$run+"/tls/"+$run),nodes_file:($runtime+"/nodes.txt"),run_not_after_utc:$until,
 packs:$packs,fcs_port:$port,fae_host:$fae,startup_timeout_seconds:$timeout,
 archive:{root:($root+"/artifacts/"+$run+"/reports")},mcp:{schema_version:1,operations:{},streams:{},callers:[{
 principal:$principal,token_env:"FCS_MCP_TOKEN",scopes:["mcp:read","mcp:call"],allowed_tools:$tools}]}}
+ if $model=="" then {} else {routing:{schema_version:1,rules:[{
 id:"local-vllm",owner:$principal,profile:"local_vllm",
 source:{name:"io.flexserv.deployments.vllm",version:"1.0.0"},model_id:$model,
 backend_key:"vllm",members:{},endpoints:$endpoints,
 controls:{inspect:{name:"io.flexserv.deployments.inspect",version:"1.0.0"},
 output:{name:"io.flexserv.deployments.output",version:"1.0.0"},
 stop:{name:"io.flexserv.deployments.stop",version:"1.0.0"}}
 } + if $credential then {credential:{binding_id:"vllm-key",value_env:"GATEWAY_VLLM_API_KEY"}} else {} end]}} end
