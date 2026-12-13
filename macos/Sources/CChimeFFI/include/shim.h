#ifndef CCHIME_FFI_SHIM_H
#define CCHIME_FFI_SHIM_H

#include "../../../../crates/ffi/include/chime_ffi.h"

#ifdef __OBJC__
#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

/// Executes `block` inside an Objective-C `@try/@catch` so `NSException`s can never crash the
/// Chime IMK daemon.
BOOL chime_objc_try(void (NS_NOESCAPE ^block)(void), NSError * _Nullable * _Nullable outError);

NS_ASSUME_NONNULL_END
#endif

#endif /* CCHIME_FFI_SHIM_H */
