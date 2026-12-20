if (PARALLEL_VALUES) {
    kv_parallel_product<KV>(p,values,params,geometry,output,thread_position_in_grid.x);
} else {
    threadgroup KV v[2048];
    threadgroup float z[2048], signs[2048];
    kv_values<false>(p,values,params,p,geometry,output,thread_position_in_grid.x,v,z,signs);
}
