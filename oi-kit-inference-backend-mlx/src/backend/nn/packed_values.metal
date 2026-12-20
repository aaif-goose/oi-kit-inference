threadgroup bfloat16_t v[2048];
threadgroup float z[2048], signs[2048];
kv_values(p,values,params,previous,geometry,output,thread_position_in_grid.x,v,z,signs);
