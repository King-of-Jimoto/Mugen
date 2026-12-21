//! `mugen-ffi`: C11 FFI boundary, OS-locked persistent SSD session store, and async worker for `libmugen`.

pub mod async_worker;
pub mod c_api;
pub mod os_lock;
pub mod session;
