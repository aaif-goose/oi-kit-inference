threadgroup KV k[256];
threadgroup float z[256], signs[256];
kv_scores(q,keys,params,geometry,scores,thread_position_in_grid.x,k,z,signs);
