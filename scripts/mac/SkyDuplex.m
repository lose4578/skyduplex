// Stable LaunchServices / TCC host. Keep this process alive for the full session.
#import <AppKit/AppKit.h>
#import <ApplicationServices/ApplicationServices.h>

@interface Launcher : NSObject <NSApplicationDelegate>
@property(nonatomic, strong) NSTask *worker;
@property(nonatomic, strong) NSRunningApplication *console;
@property(nonatomic) BOOL quitting;
@end

@implementation Launcher
- (void)finish:(int)code {
    if (self.quitting) {
        [NSApp replyToApplicationShouldTerminate:YES];
        return;
    }
    if (code != 0) {
        NSDictionary *messages = @{
            @10: @"请检查 ~/.config/skyduplex/app/launcher.conf 中的 endpoint 和 ssh_host。",
            @11: @"请检查 dashscope.env。使用 WSS 时，app/api-key 须为当前用户所有、权限为 600 的单行文件。",
            @12: @"SSH 隧道不可用或已断开。请检查网络、SSH 登录和本地转发端口，再重新启动。",
            @13: @"控制台意外退出。请检查服务连接、屏幕录制权限和项目虚拟环境。"
        };
        NSAlert *alert = [[NSAlert alloc] init];
        alert.messageText = @"SkyDuplex 无法继续运行";
        alert.informativeText = messages[@(code)] ?: @"请确认仓库和 .venv 仍在原路径，并重新运行 scripts/mac/install-app.sh。";
        [NSApp activateIgnoringOtherApps:YES];
        [alert runModal];
    }
    [NSApp terminate:nil];
}

- (void)applicationDidFinishLaunching:(NSNotification *)notification {
    NSMenu *menu = [[NSMenu alloc] init];
    NSMenuItem *item = [menu addItemWithTitle:@"SkyDuplex" action:NULL keyEquivalent:@""];
    item.submenu = [[NSMenu alloc] initWithTitle:@"SkyDuplex"];
    [item.submenu addItemWithTitle:@"退出 SkyDuplex" action:@selector(terminate:) keyEquivalent:@"q"];
    NSApp.mainMenu = menu;

    NSString *root = [[NSBundle mainBundle] objectForInfoDictionaryKey:@"SkyDuplexRoot"];
    NSString *python = [root stringByAppendingPathComponent:@".venv/bin/python"];
    NSString *script = [root stringByAppendingPathComponent:@"scripts/mac/launcher.py"];
    if (!root.length || ![[NSFileManager defaultManager] isExecutableFileAtPath:python] ||
        ![[NSFileManager defaultManager] isReadableFileAtPath:script]) {
        [self finish:1];
        return;
    }
    if (!CGPreflightScreenCaptureAccess() || !AXIsProcessTrusted()) {
        NSAlert *permissions = [[NSAlert alloc] init];
        permissions.messageText = @"允许 SkyDuplex 读取屏幕和控制输入";
        permissions.informativeText = @"读取屏幕需要屏幕录制权限。执行点击和键入需要辅助功能权限。授权后可能需要退出并重新打开 SkyDuplex。";
        [permissions addButtonWithTitle:@"申请权限"];
        [permissions addButtonWithTitle:@"稍后"];
        if ([permissions runModal] == NSAlertFirstButtonReturn) {
            if (!AXIsProcessTrusted())
                AXIsProcessTrustedWithOptions((__bridge CFDictionaryRef)@{(__bridge NSString *)kAXTrustedCheckOptionPrompt: @YES});
            if (!CGPreflightScreenCaptureAccess()) CGRequestScreenCaptureAccess();
        }
    }

    self.worker = [[NSTask alloc] init];
    self.worker.executableURL = [NSURL fileURLWithPath:python];
    self.worker.currentDirectoryURL = [NSURL fileURLWithPath:root];
    self.worker.arguments = @[@"-I", @"-B", script];
    self.worker.standardError = [NSFileHandle fileHandleWithNullDevice];
    NSPipe *pipe = [NSPipe pipe];
    self.worker.standardOutput = pipe;
    __weak Launcher *owner = self;
    pipe.fileHandleForReading.readabilityHandler = ^(NSFileHandle *handle) {
        NSData *data = handle.availableData;
        handle.readabilityHandler = nil;
        pid_t pid = [[[NSString alloc] initWithData:data encoding:NSASCIIStringEncoding] intValue];
        if (pid > 0) dispatch_async(dispatch_get_main_queue(), ^{
            owner.console = [NSRunningApplication runningApplicationWithProcessIdentifier:pid];
        });
    };
    self.worker.terminationHandler = ^(NSTask *task) {
        dispatch_async(dispatch_get_main_queue(), ^{ [owner finish:task.terminationStatus]; });
    };
    if (![self.worker launchAndReturnError:NULL]) [self finish:1];
}

- (BOOL)applicationShouldHandleReopen:(NSApplication *)sender hasVisibleWindows:(BOOL)flag {
    if (self.console && !self.console.terminated)
        [self.console activateWithOptions:NSApplicationActivateIgnoringOtherApps];
    return NO;
}

- (NSApplicationTerminateReply)applicationShouldTerminate:(NSApplication *)sender {
    if (!self.worker.running) return NSTerminateNow;
    self.quitting = YES;
    [self.worker terminate];
    return NSTerminateLater;
}
@end

int main(void) {
    @autoreleasepool {
        NSApplication *app = [NSApplication sharedApplication];
        Launcher * __attribute__((objc_precise_lifetime)) delegate = [[Launcher alloc] init];
        app.delegate = delegate;
        [app run];
    }
    return 0;
}
