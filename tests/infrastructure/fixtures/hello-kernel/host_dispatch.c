// Forward opaque runtime handles to the AOT dispatch boundary.
typedef unsigned int udoncl_buffer;
typedef unsigned int udoncl_dispatch_desc;
typedef unsigned int udoncl_event;

extern udoncl_event __udoncl_dispatch(udoncl_dispatch_desc desc,
                                      udoncl_buffer output);

udoncl_event request_square_plus_one(udoncl_buffer output,
                                     udoncl_dispatch_desc desc) {
  return __udoncl_dispatch(desc, output);
}
