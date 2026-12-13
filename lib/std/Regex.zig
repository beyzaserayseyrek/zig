//! Regular expressions with guaranteed linear-time matching.
//!
//! A pattern is parsed into a syntax tree, compiled into a Thompson NFA and
//! executed by simulating that NFA (a "Pike VM"): every live NFA state is
//! advanced in lock-step, one input byte at a time. Because each NFA state is
//! kept at most once per input position, matching takes O(pattern × input)
//! time in the worst case. Unlike backtracking engines, there is no input that
//! makes matching take exponential time, so patterns such as `(a*)*b` or
//! `(a|aa)*c` are safe to run on untrusted input (no "ReDoS").
//!
//! The engine works on bytes, not Unicode code points.
//!
//! Matches follow leftmost-first semantics, like Perl, PCRE and RE2: the
//! leftmost match wins, and among those the one the pattern prefers. When a
//! repetition is applied to something that can match the empty string, such
//! as `(a|)*`, the chosen match can differ from that of a backtracking engine;
//! RE2 and Rust's `regex` crate behave the same way as this implementation.
//!
//! Supported syntax:
//!
//! | Syntax        | Meaning                                                    |
//! |---------------|------------------------------------------------------------|
//! | `x`           | the byte `x`                                               |
//! | `.`           | any byte except `\n`                                       |
//! | `[abc]`       | any of the listed bytes; ranges like `a-z` are allowed     |
//! | `[^abc]`      | any byte not listed                                        |
//! | `\d \w \s`    | digit, word byte (`[0-9A-Za-z_]`), whitespace              |
//! | `\D \W \S`    | the complements of the above                               |
//! | `\n \t \r`    | newline, tab, carriage return                              |
//! | `\x`          | the punctuation byte `x` taken literally, e.g. `\.` `\*`   |
//! | `xy`          | `x` followed by `y`                                        |
//! | `x\|y`        | `x` or `y` (`x` preferred)                                 |
//! | `(x)`         | grouping                                                   |
//! | `x* x+ x?`    | zero or more, one or more, zero or one (greedy)            |
//! | `x{n}`        | exactly `n` times                                          |
//! | `x{n,}`       | at least `n` times                                         |
//! | `x{n,m}`      | between `n` and `m` times                                  |
//! | `x*? x+? ...` | non-greedy (lazy) versions of every repetition             |
//! | `^ $`         | start and end of the input                                 |

const std = @import("std.zig");
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;
const testing = std.testing;
const Regex = @This();

/// The compiled NFA. `program[0]` is the start state.
program: []const Inst,
/// Byte sets referenced by `Inst.class`.
classes: []const ByteSet,

/// Upper bound for the `n` and `m` in `{n,m}`.
pub const max_repeat = 1000;
/// Upper bound for the number of NFA states a pattern may compile to.
pub const max_program_len = 100_000;
/// Upper bound for the nesting depth of groups and repetitions.
pub const max_nesting = 250;

pub const ByteSet = std.StaticBitSet(256);

/// One state of the Thompson NFA.
pub const Inst = union(enum) {
    /// Consume the given byte.
    byte: u8,
    /// Consume any byte except `\n`.
    any,
    /// Consume any byte in `classes[index]`.
    class: u32,
    /// Epsilon transition to both targets; `first` has priority.
    split: struct { first: u32, second: u32 },
    /// Epsilon transition to the target.
    jump: u32,
    /// Epsilon transition taken only at the start of the input.
    assert_start,
    /// Epsilon transition taken only at the end of the input.
    assert_end,
    /// Accepting state.
    match,
};

/// The location of a match in the searched input.
pub const Match = struct {
    start: usize,
    end: usize,

    pub fn slice(m: Match, input: []const u8) []const u8 {
        return input[m.start..m.end];
    }
};

pub const CompileError = error{
    /// The pattern ended in the middle of a construct, e.g. `[a-` or `\`.
    UnexpectedEnd,
    /// A `(` without a matching `)` or a `)` without a matching `(`.
    UnbalancedParenthesis,
    /// A repetition operator with nothing in front of it, e.g. `*a` or `a**`.
    NothingToRepeat,
    /// An unknown escape such as `\q`.
    InvalidEscape,
    /// A malformed character class such as `[]` or `[z-a]`.
    InvalidClass,
    /// A malformed `{n,m}`, or `n > m`, or a count above `max_repeat`.
    InvalidRepetition,
    /// The pattern compiles to more than `max_program_len` states or nests
    /// deeper than `max_nesting`.
    PatternTooComplex,
} || Allocator.Error;

/// Compiles `pattern`. The result does not reference `pattern`.
/// Call `deinit` to free it.
pub fn compile(gpa: Allocator, pattern: []const u8) CompileError!Regex {
    var p: Parser = .{ .gpa = gpa, .src = pattern };
    defer p.nodes.deinit(gpa);
    defer p.extra.deinit(gpa);
    errdefer p.classes.deinit(gpa);

    const root = try p.parseAlternation();
    if (p.index != p.src.len) {
        // The only way for the top-level alternation to stop early is `)`.
        std.debug.assert(p.src[p.index] == ')');
        return error.UnbalancedParenthesis;
    }

    var c: Compiler = .{ .gpa = gpa, .nodes = p.nodes.items, .extra = p.extra.items };
    errdefer c.program.deinit(gpa);
    try c.emit(root);
    _ = try c.append(.match);

    const program = try c.program.toOwnedSlice(gpa);
    errdefer gpa.free(program);
    return .{
        .program = program,
        .classes = try p.classes.toOwnedSlice(gpa),
    };
}

pub fn deinit(re: *Regex, gpa: Allocator) void {
    gpa.free(re.program);
    gpa.free(re.classes);
    re.* = undefined;
}

/// Returns true if the whole of `input` matches the pattern.
pub fn isMatch(re: *const Regex, gpa: Allocator, input: []const u8) Allocator.Error!bool {
    var vm: Vm = try .init(gpa, re);
    defer vm.deinit(gpa);
    return vm.run(input, .full) != null;
}

/// Returns the leftmost match of the pattern in `input`, or null.
/// Among the matches starting at the leftmost position, the one preferred
/// by the pattern is returned: greedy repetitions match as much as possible,
/// lazy ones as little as possible, and `x|y` prefers `x`.
pub fn find(re: *const Regex, gpa: Allocator, input: []const u8) Allocator.Error!?Match {
    var vm: Vm = try .init(gpa, re);
    defer vm.deinit(gpa);
    return vm.run(input, .search);
}

/// Prints the compiled NFA, one state per line. Useful for learning and
/// debugging; the output format is not stable.
pub fn format(re: Regex, w: *Writer) Writer.Error!void {
    for (re.program, 0..) |inst, pc| {
        try w.print("{d:>4}: ", .{pc});
        switch (inst) {
            .byte => |b| if (std.ascii.isPrint(b))
                try w.print("byte '{c}'\n", .{b})
            else
                try w.print("byte 0x{x:0>2}\n", .{b}),
            .any => try w.writeAll("any\n"),
            .class => |i| {
                try w.writeAll("class [");
                const set = re.classes[i];
                var b: usize = 0;
                while (b < 256) : (b += 1) {
                    if (!set.isSet(b)) continue;
                    var end = b;
                    while (end + 1 < 256 and set.isSet(end + 1)) end += 1;
                    try w.print("{x:0>2}", .{b});
                    if (end != b) try w.print("-{x:0>2}", .{end});
                    try w.writeByte(' ');
                    b = end;
                }
                try w.writeAll("]\n");
            },
            .split => |s| try w.print("split {d}, {d}\n", .{ s.first, s.second }),
            .jump => |t| try w.print("jump {d}\n", .{t}),
            .assert_start => try w.writeAll("assert start\n"),
            .assert_end => try w.writeAll("assert end\n"),
            .match => try w.writeAll("match\n"),
        }
    }
}

// ---------------------------------------------------------------------------
// Parsing: pattern -> syntax tree
// ---------------------------------------------------------------------------

const Node = union(enum) {
    empty,
    byte: u8,
    any,
    class: u32,
    assert_start,
    assert_end,
    /// Children are `extra[start..][0..len]`.
    concat: struct { start: u32, len: u32 },
    /// Alternatives are `extra[start..][0..len]`, in priority order.
    alternation: struct { start: u32, len: u32 },
    repeat: struct { child: u32, min: u32, max: ?u32, greedy: bool },
};

const Parser = struct {
    gpa: Allocator,
    src: []const u8,
    index: usize = 0,
    depth: u32 = 0,
    nodes: std.ArrayList(Node) = .empty,
    extra: std.ArrayList(u32) = .empty,
    classes: std.ArrayList(ByteSet) = .empty,

    fn addNode(p: *Parser, node: Node) Allocator.Error!u32 {
        try p.nodes.append(p.gpa, node);
        return @intCast(p.nodes.items.len - 1);
    }

    fn peek(p: *Parser) ?u8 {
        return if (p.index < p.src.len) p.src[p.index] else null;
    }

    fn next(p: *Parser) CompileError!u8 {
        const c = p.peek() orelse return error.UnexpectedEnd;
        p.index += 1;
        return c;
    }

    /// alternation = concatenation ('|' concatenation)*
    fn parseAlternation(p: *Parser) CompileError!u32 {
        p.depth += 1;
        defer p.depth -= 1;
        if (p.depth > max_nesting) return error.PatternTooComplex;

        const first = try p.parseConcatenation();
        if (p.peek() != '|') return first;
        var alternatives: std.ArrayList(u32) = .empty;
        defer alternatives.deinit(p.gpa);
        try alternatives.append(p.gpa, first);
        while (p.peek() == '|') {
            p.index += 1;
            try alternatives.append(p.gpa, try p.parseConcatenation());
        }
        return p.addList(.alternation, alternatives.items);
    }

    /// concatenation = repetition*
    fn parseConcatenation(p: *Parser) CompileError!u32 {
        var children: std.ArrayList(u32) = .empty;
        defer children.deinit(p.gpa);
        while (p.peek()) |c| {
            if (c == '|' or c == ')') break;
            try children.append(p.gpa, try p.parseRepetition());
        }
        switch (children.items.len) {
            0 => return p.addNode(.empty),
            1 => return children.items[0],
            else => return p.addList(.concat, children.items),
        }
    }

    fn addList(p: *Parser, comptime tag: std.meta.Tag(Node), items: []const u32) Allocator.Error!u32 {
        const start: u32 = @intCast(p.extra.items.len);
        try p.extra.appendSlice(p.gpa, items);
        return p.addNode(@unionInit(Node, @tagName(tag), .{ .start = start, .len = @intCast(items.len) }));
    }

    /// repetition = atom (('*' | '+' | '?' | '{n,m}') '?'?)?
    fn parseRepetition(p: *Parser) CompileError!u32 {
        const atom = try p.parseAtom();
        const c = p.peek() orelse return atom;
        var min: u32 = undefined;
        var max: ?u32 = undefined;
        switch (c) {
            '*' => {
                p.index += 1;
                min = 0;
                max = null;
            },
            '+' => {
                p.index += 1;
                min = 1;
                max = null;
            },
            '?' => {
                p.index += 1;
                min = 0;
                max = 1;
            },
            '{' => {
                p.index += 1;
                min = try p.parseCount();
                max = min;
                if (p.peek() == ',') {
                    p.index += 1;
                    max = if (p.peek() == '}') null else try p.parseCount();
                }
                if (try p.next() != '}') return error.InvalidRepetition;
                if (max) |m| if (min > m) return error.InvalidRepetition;
            },
            else => return atom,
        }
        var greedy = true;
        if (p.peek() == '?') {
            p.index += 1;
            greedy = false;
        }
        // Stacked repetitions such as `a**` are almost always a mistake.
        if (p.peek()) |n| switch (n) {
            '*', '+', '?', '{' => return error.NothingToRepeat,
            else => {},
        };
        return p.addNode(.{ .repeat = .{ .child = atom, .min = min, .max = max, .greedy = greedy } });
    }

    fn parseCount(p: *Parser) CompileError!u32 {
        const start = p.index;
        while (p.peek()) |c| switch (c) {
            '0'...'9' => p.index += 1,
            else => break,
        };
        if (p.index == start) return error.InvalidRepetition;
        const n = std.fmt.parseInt(u32, p.src[start..p.index], 10) catch return error.InvalidRepetition;
        if (n > max_repeat) return error.InvalidRepetition;
        return n;
    }

    fn parseAtom(p: *Parser) CompileError!u32 {
        const c = try p.next();
        switch (c) {
            '(' => {
                const inner = try p.parseAlternation();
                if (p.peek() != ')') return error.UnbalancedParenthesis;
                p.index += 1;
                return inner;
            },
            ')' => unreachable, // handled by parseConcatenation
            '*', '+', '?', '{' => return error.NothingToRepeat,
            '.' => return p.addNode(.any),
            '^' => return p.addNode(.assert_start),
            '$' => return p.addNode(.assert_end),
            '[' => return p.addNode(.{ .class = try p.parseClass() }),
            '\\' => {
                const e = try p.next();
                if (escapeClass(e)) |set| return p.addClass(set);
                return p.addNode(.{ .byte = try escapeByte(e) });
            },
            else => return p.addNode(.{ .byte = c }),
        }
    }

    fn addClass(p: *Parser, set: ByteSet) CompileError!u32 {
        try p.classes.append(p.gpa, set);
        return p.addNode(.{ .class = @intCast(p.classes.items.len - 1) });
    }

    /// Parses the part of a class after `[` and returns its index.
    fn parseClass(p: *Parser) CompileError!u32 {
        var set: ByteSet = .empty;
        const negated = p.peek() == '^';
        if (negated) p.index += 1;
        var first = true;
        while (true) {
            var lo = try p.next();
            if (lo == ']' and !first) break;
            first = false;
            if (lo == '\\') {
                const e = try p.next();
                if (escapeClass(e)) |s| {
                    set.setUnion(s);
                    continue;
                }
                lo = try escapeByte(e);
            }
            var hi = lo;
            if (p.peek() == '-' and p.index + 1 < p.src.len and p.src[p.index + 1] != ']') {
                p.index += 1;
                hi = try p.next();
                if (hi == '\\') hi = try escapeByte(try p.next());
                if (hi < lo) return error.InvalidClass;
            }
            set.setRangeValue(.{ .start = lo, .end = @as(usize, hi) + 1 }, true);
        }
        if (negated) set.toggleAll();
        try p.classes.append(p.gpa, set);
        return @intCast(p.classes.items.len - 1);
    }

    fn escapeClass(e: u8) ?ByteSet {
        var set: ByteSet = .empty;
        switch (std.ascii.toLower(e)) {
            'd' => set.setRangeValue(.{ .start = '0', .end = '9' + 1 }, true),
            'w' => {
                set.setRangeValue(.{ .start = '0', .end = '9' + 1 }, true);
                set.setRangeValue(.{ .start = 'a', .end = 'z' + 1 }, true);
                set.setRangeValue(.{ .start = 'A', .end = 'Z' + 1 }, true);
                set.set('_');
            },
            's' => for (std.ascii.whitespace) |w| set.set(w),
            else => return null,
        }
        if (std.ascii.isUpper(e)) set.toggleAll();
        return set;
    }

    fn escapeByte(e: u8) CompileError!u8 {
        return switch (e) {
            'n' => '\n',
            't' => '\t',
            'r' => '\r',
            else => if (std.ascii.isPrint(e) and !std.ascii.isAlphanumeric(e)) e else error.InvalidEscape,
        };
    }
};

// ---------------------------------------------------------------------------
// Compilation: syntax tree -> Thompson NFA
// ---------------------------------------------------------------------------

const Compiler = struct {
    gpa: Allocator,
    nodes: []const Node,
    extra: []const u32,
    program: std.ArrayList(Inst) = .empty,

    fn append(c: *Compiler, inst: Inst) CompileError!u32 {
        if (c.program.items.len >= max_program_len) return error.PatternTooComplex;
        try c.program.append(c.gpa, inst);
        return @intCast(c.program.items.len - 1);
    }

    fn pc(c: *Compiler) u32 {
        return @intCast(c.program.items.len);
    }

    /// Emits a split whose targets are filled in later with `patchSplit`.
    fn splitPlaceholder(c: *Compiler) CompileError!u32 {
        return c.append(.{ .split = .{ .first = undefined, .second = undefined } });
    }

    /// `taken` is where the preferred branch goes, `skipped` the other one.
    fn patchSplit(c: *Compiler, at: u32, greedy: bool, taken: u32, skipped: u32) void {
        c.program.items[at] = .{ .split = if (greedy)
            .{ .first = taken, .second = skipped }
        else
            .{ .first = skipped, .second = taken } };
    }

    fn emit(c: *Compiler, index: u32) CompileError!void {
        switch (c.nodes[index]) {
            .empty => {},
            .byte => |b| _ = try c.append(.{ .byte = b }),
            .any => _ = try c.append(.any),
            .class => |i| _ = try c.append(.{ .class = i }),
            .assert_start => _ = try c.append(.assert_start),
            .assert_end => _ = try c.append(.assert_end),
            .concat => |s| for (c.extra[s.start..][0..s.len]) |child| try c.emit(child),
            .alternation => |a| {
                //     split L1, L2
                // L1: <first>
                //     jump END
                // L2: split L3, L4
                // L3: <second>
                //     jump END
                // L4: <last>
                // END:
                const alternatives = c.extra[a.start..][0..a.len];
                var jumps: std.ArrayList(u32) = .empty;
                defer jumps.deinit(c.gpa);
                for (alternatives[0 .. a.len - 1]) |alt| {
                    const split = try c.splitPlaceholder();
                    try c.emit(alt);
                    try jumps.append(c.gpa, try c.append(.{ .jump = undefined }));
                    c.program.items[split] = .{ .split = .{ .first = split + 1, .second = c.pc() } };
                }
                try c.emit(alternatives[a.len - 1]);
                const end = c.pc();
                for (jumps.items) |j| c.program.items[j] = .{ .jump = end };
            },
            .repeat => |r| {
                // The mandatory copies: <child> × min.
                for (0..r.min) |_| try c.emit(r.child);
                if (r.max) |max| {
                    // The optional copies, each one skippable:
                    //     split L1, END
                    // L1: <child>
                    //     split L2, END
                    // L2: <child> ...
                    // END:
                    var splits: std.ArrayList(u32) = .empty;
                    defer splits.deinit(c.gpa);
                    for (r.min..max) |_| {
                        try splits.append(c.gpa, try c.splitPlaceholder());
                        try c.emit(r.child);
                    }
                    const end = c.pc();
                    for (splits.items) |s| c.patchSplit(s, r.greedy, s + 1, end);
                } else {
                    // Unbounded, i.e. Kleene star:
                    // L1: split L2, L3
                    // L2: <child>
                    //     jump L1
                    // L3:
                    const split = try c.splitPlaceholder();
                    try c.emit(r.child);
                    _ = try c.append(.{ .jump = split });
                    c.patchSplit(split, r.greedy, split + 1, c.pc());
                }
            },
        }
    }
};

// ---------------------------------------------------------------------------
// Matching: simulate the NFA on all states at once (Pike VM)
// ---------------------------------------------------------------------------

const Vm = struct {
    program: []const Inst,
    classes: []const ByteSet,
    /// Live threads at the current input position, highest priority first.
    current: ThreadList,
    /// Live threads at the next input position.
    next: ThreadList,
    /// `seen[pc] == generation` means state `pc` was already added to the
    /// list being built. This keeps every NFA state at most once per input
    /// position, which is what bounds the running time.
    seen: []u32,
    generation: u32 = 0,
    stack: []u32,

    const Thread = struct { pc: u32, start: usize };
    const ThreadList = struct {
        items: []Thread,
        len: usize = 0,
    };
    const Mode = enum { full, search };

    fn init(gpa: Allocator, re: *const Regex) Allocator.Error!Vm {
        const n = re.program.len;
        const current = try gpa.alloc(Thread, n);
        errdefer gpa.free(current);
        const next = try gpa.alloc(Thread, n);
        errdefer gpa.free(next);
        const seen = try gpa.alloc(u32, n);
        errdefer gpa.free(seen);
        @memset(seen, 0);
        // Every state is expanded at most once per list and pushes at most
        // two successors, so 2n + 1 entries are always enough.
        const stack = try gpa.alloc(u32, 2 * n + 1);
        return .{
            .program = re.program,
            .classes = re.classes,
            .current = .{ .items = current },
            .next = .{ .items = next },
            .seen = seen,
            .stack = stack,
        };
    }

    fn deinit(vm: *Vm, gpa: Allocator) void {
        gpa.free(vm.current.items);
        gpa.free(vm.next.items);
        gpa.free(vm.seen);
        gpa.free(vm.stack);
    }

    /// Adds the thread `pc` and everything reachable from it through epsilon
    /// transitions (the epsilon closure) to `list`, in priority order.
    fn addThread(vm: *Vm, list: *ThreadList, start_pc: u32, start: usize, pos: usize, input_len: usize) void {
        var sp: usize = 0;
        vm.stack[sp] = start_pc;
        sp += 1;
        while (sp > 0) {
            sp -= 1;
            const pc = vm.stack[sp];
            if (vm.seen[pc] == vm.generation) continue;
            vm.seen[pc] = vm.generation;
            switch (vm.program[pc]) {
                .jump => |target| {
                    vm.stack[sp] = target;
                    sp += 1;
                },
                .split => |s| {
                    // Push the lower-priority branch first so the
                    // higher-priority one is explored first.
                    vm.stack[sp] = s.second;
                    vm.stack[sp + 1] = s.first;
                    sp += 2;
                },
                .assert_start => if (pos == 0) {
                    vm.stack[sp] = pc + 1;
                    sp += 1;
                },
                .assert_end => if (pos == input_len) {
                    vm.stack[sp] = pc + 1;
                    sp += 1;
                },
                .byte, .any, .class, .match => {
                    list.items[list.len] = .{ .pc = pc, .start = start };
                    list.len += 1;
                },
            }
        }
    }

    fn startList(vm: *Vm) void {
        vm.generation +%= 1;
        if (vm.generation == 0) {
            // Wrapped around; reset so stale marks cannot collide.
            @memset(vm.seen, 0);
            vm.generation = 1;
        }
    }

    fn run(vm: *Vm, input: []const u8, mode: Mode) ?Match {
        var result: ?Match = null;
        vm.current.len = 0;
        vm.startList();
        vm.addThread(&vm.current, 0, 0, 0, input.len);

        var pos: usize = 0;
        while (true) {
            vm.next.len = 0;
            vm.startList();
            const byte: ?u8 = if (pos < input.len) input[pos] else null;

            for (vm.current.items[0..vm.current.len]) |t| {
                const consumed = switch (vm.program[t.pc]) {
                    .byte => |b| byte == b,
                    .any => byte != null and byte != '\n',
                    .class => |i| if (byte) |b| vm.classes[i].isSet(b) else false,
                    .match => {
                        if (mode == .full and pos != input.len) continue;
                        result = .{ .start = t.start, .end = pos };
                        // All remaining threads have lower priority.
                        break;
                    },
                    .split, .jump, .assert_start, .assert_end => unreachable,
                };
                if (consumed) vm.addThread(&vm.next, t.pc + 1, t.start, pos + 1, input.len);
            }

            if (pos == input.len) break;
            pos += 1;
            // Unanchored search: start a new, lowest-priority attempt at
            // every position until something has matched.
            if (mode == .search and result == null) vm.addThread(&vm.next, 0, pos, pos, input.len);
            // A search must go on even without live threads: a later
            // starting position may still match, e.g. `$`.
            if (vm.next.len == 0 and (mode == .full or result != null)) break;
            std.mem.swap(ThreadList, &vm.current, &vm.next);
        }
        return result;
    }
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

fn expectFull(pattern: []const u8, input: []const u8, expected: bool) !void {
    var re = try compile(testing.allocator, pattern);
    defer re.deinit(testing.allocator);
    testing.expectEqual(expected, try re.isMatch(testing.allocator, input)) catch |err| {
        std.debug.print("pattern \"{f}\" on input \"{f}\"\n", .{ std.zig.fmtString(pattern), std.zig.fmtString(input) });
        return err;
    };
}

fn expectFind(pattern: []const u8, input: []const u8, expected: ?[]const u8) !void {
    var re = try compile(testing.allocator, pattern);
    defer re.deinit(testing.allocator);
    const m = try re.find(testing.allocator, input);
    if (expected) |e| {
        const actual = (m orelse {
            std.debug.print("pattern \"{f}\": expected \"{f}\", found no match\n", .{ std.zig.fmtString(pattern), std.zig.fmtString(e) });
            return error.TestExpectedEqual;
        }).slice(input);
        testing.expectEqualStrings(e, actual) catch |err| {
            std.debug.print("pattern \"{f}\" on input \"{f}\"\n", .{ std.zig.fmtString(pattern), std.zig.fmtString(input) });
            return err;
        };
    } else if (m) |found| {
        std.debug.print("pattern \"{f}\": expected no match, found \"{f}\"\n", .{ std.zig.fmtString(pattern), std.zig.fmtString(found.slice(input)) });
        return error.TestExpectedEqual;
    }
}

test "literals and concatenation" {
    try expectFull("", "", true);
    try expectFull("", "a", false);
    try expectFull("abc", "abc", true);
    try expectFull("abc", "ab", false);
    try expectFull("abc", "abcd", false);
    try expectFull("a.c", "abc", true);
    try expectFull("a.c", "a\nc", false);
}

test "alternation" {
    try expectFull("cat|dog", "cat", true);
    try expectFull("cat|dog", "dog", true);
    try expectFull("cat|dog", "cow", false);
    try expectFull("a|", "", true);
    try expectFull("(a|b)(c|d)", "bd", true);
    try expectFind("a|ab", "ab", "a"); // leftmost-first, like Perl and RE2
}

test "repetition" {
    try expectFull("a*", "", true);
    try expectFull("a*", "aaaa", true);
    try expectFull("a+", "", false);
    try expectFull("a+", "aaa", true);
    try expectFull("colou?r", "color", true);
    try expectFull("colou?r", "colour", true);
    try expectFull("(ab)*", "ababab", true);
    try expectFull("(ab)*", "ababa", false);
    try expectFull("a{3}", "aaa", true);
    try expectFull("a{3}", "aa", false);
    try expectFull("a{2,}", "a", false);
    try expectFull("a{2,}", "aaaaa", true);
    try expectFull("a{2,3}", "aaa", true);
    try expectFull("a{2,3}", "aaaa", false);
    try expectFull("a{0}", "", true);
    try expectFull("(a|b){2}c", "bac", true);
}

test "greedy and lazy" {
    try expectFind("a+", "baaab", "aaa");
    try expectFind("a+?", "baaab", "a");
    try expectFind("<.*>", "<a><b>", "<a><b>");
    try expectFind("<.*?>", "<a><b>", "<a>");
    try expectFind("a{2,4}", "aaaaa", "aaaa");
    try expectFind("a{2,4}?", "aaaaa", "aa");
    try expectFind("x??y", "xy", "xy");
}

test "classes and escapes" {
    try expectFull("[abc]+", "cab", true);
    try expectFull("[a-z]+", "hello", true);
    try expectFull("[a-z]+", "Hello", false);
    try expectFull("[^0-9]+", "abc", true);
    try expectFull("[^0-9]+", "a1c", false);
    try expectFull("[]a]", "]", true);
    try expectFull("[a-]", "-", true);
    try expectFull("[\\d.]+", "3.14", true);
    try expectFull("\\d{3}-\\d{4}", "555-1234", true);
    try expectFull("\\w+", "zig_0", true);
    try expectFull("\\W", "_", false);
    try expectFull("a\\sb", "a\tb", true);
    try expectFull("\\S", " ", false);
    try expectFull("\\.\\*\\+\\?\\(\\)\\[\\]\\{\\}\\|\\\\\\^\\$", ".*+?()[]{}|\\^$", true);
    try expectFull("a\\nb", "a\nb", true);
}

test "anchors and search" {
    try expectFind("b+", "abbbc", "bbb");
    try expectFind("^b", "abc", null);
    try expectFind("^a", "abc", "a");
    try expectFind("c$", "abc", "c");
    try expectFind("b$", "abc", null);
    try expectFind("x*", "abc", "");
    try expectFind("$", "abc", "");
    try expectFind("c|$", "ab", "");
    try expectFind("\\d+", "order 66 and 99", "66");
    try expectFind("[a-z]+@[a-z]+\\.(com|org)", "mail me: zig@ziglang.org!", "zig@ziglang.org");
    try expectFull("^abc$", "abc", true);
}

test "syntax errors" {
    const gpa = testing.allocator;
    try testing.expectError(error.UnbalancedParenthesis, compile(gpa, "(a"));
    try testing.expectError(error.UnbalancedParenthesis, compile(gpa, "a)"));
    try testing.expectError(error.NothingToRepeat, compile(gpa, "*a"));
    try testing.expectError(error.NothingToRepeat, compile(gpa, "a**"));
    try testing.expectError(error.NothingToRepeat, compile(gpa, "(|*)"));
    try testing.expectError(error.UnexpectedEnd, compile(gpa, "a\\"));
    try testing.expectError(error.UnexpectedEnd, compile(gpa, "[ab"));
    try testing.expectError(error.InvalidEscape, compile(gpa, "\\q"));
    try testing.expectError(error.InvalidClass, compile(gpa, "[z-a]"));
    try testing.expectError(error.InvalidRepetition, compile(gpa, "a{3,2}"));
    try testing.expectError(error.InvalidRepetition, compile(gpa, "a{,2}"));
    try testing.expectError(error.UnexpectedEnd, compile(gpa, "a{2"));
    try testing.expectError(error.InvalidRepetition, compile(gpa, "a{1001}"));
    try testing.expectError(error.PatternTooComplex, compile(gpa, "((a{1000}){1000})"));
    const deep = @as([300]u8, @splat('(')) ++ @as([300]u8, @splat(')'));
    try testing.expectError(error.PatternTooComplex, compile(gpa, &deep));
}

fn repeated(comptime s: []const u8, comptime n: usize) [s.len * n]u8 {
    @setEvalBranchQuota(10 * s.len * n);
    var result: [s.len * n]u8 = undefined;
    for (0..n) |i| result[i * s.len ..][0..s.len].* = s[0..s.len].*;
    return result;
}

test "many alternatives" {
    const words = repeated("a|", 20000) ++ "zig";
    try expectFull(words, "zig", true);
    try expectFull(words, "zag", false);
}

test "no catastrophic backtracking" {
    // Each of these takes exponential time in a backtracking engine:
    // a backtracking matcher tries all 2^n ways to split the input.
    const input: [5000]u8 = @splat('a');
    try expectFull("(a*)*b", &input, false);
    try expectFull("(a|a)*b", &input, false);
    try expectFull("(a|aa)*c", &input, false);
    try expectFull("(a?){100}a{100}", input[0..100], true);
    const xs: [5000]u8 = @splat('x');
    try expectFind("(x+x+)+y", &xs, null);
}

test "empty loops terminate" {
    try expectFull("(a*)*", "aaa", true);
    try expectFull("(a*)+", "", true);
    try expectFull("(|a)*b", "aab", true);
    try expectFull("(^)*a", "a", true);
}

test "format prints the NFA" {
    var re = try compile(testing.allocator, "a(b|c)*");
    defer re.deinit(testing.allocator);
    var buf: [256]u8 = undefined;
    var w: Writer = .fixed(&buf);
    try re.format(&w);
    try testing.expectEqualStrings(
        \\   0: byte 'a'
        \\   1: split 2, 7
        \\   2: split 3, 5
        \\   3: byte 'b'
        \\   4: jump 6
        \\   5: byte 'c'
        \\   6: jump 1
        \\   7: match
        \\
    , w.buffered());
}

test "compile fuzz: never crashes, never loops" {
    // Every pattern over a small alphabet up to length 4 either fails to
    // compile with an error or produces a regex that can be run.
    const alphabet = "a(|)*+?{2,}[^]\\.$";
    var buf: [4]u8 = undefined;
    var idx: [4]usize = undefined;
    var len: usize = 1;
    while (len <= 3) : (len += 1) {
        @memset(idx[0..len], 0);
        outer: while (true) {
            for (0..len) |i| buf[i] = alphabet[idx[i]];
            if (compile(testing.allocator, buf[0..len])) |re_const| {
                var re = re_const;
                defer re.deinit(testing.allocator);
                _ = try re.find(testing.allocator, "aa(a)");
                _ = try re.isMatch(testing.allocator, "a");
            } else |_| {}
            var k: usize = 0;
            while (k < len) : (k += 1) {
                idx[k] += 1;
                if (idx[k] < alphabet.len) continue :outer;
                idx[k] = 0;
            }
            break;
        }
    }
}
