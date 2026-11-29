#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Random draws whose order the compiler chooses, found on the syntax tree.

  draw_order_scan.py [--cxx <clang++>] [--define <macro>]... <source.cpp>...
  draw_order_scan.py --expect tools/draw_order_planted.cc

The generator of the campaign models draws from oracle::rng_t (tests/oracle.hpp).
Two draws inside one expression that the language does not sequence (two
arguments of one call, the two operands of + or *) are made in an order that
the compiler chooses: clang takes them from left to right and GCC need not, so
the same seed gives two models (results/numeric/gen_order/README.txt). This
script lists every such place, and every place that only C++17 sequences.

It reads the syntax tree that clang prints for each source file
(-Xclang -ast-dump=json, for the declarations of the namespaces gprs and
gprs_tools, of unnamed namespaces and of main), so it needs clang as the
compiler and no build. What it does with the tree:

1. A draw is a call of a member function of rng_t (next, uniform, chance). A
   drawing function is a function or a lambda whose body holds a draw or a call
   of a drawing function, over all source files given (matched by mangled
   name). A draw site is a call of either.
2. For every expression of every function body it counts the draw sites below
   each operand, without the bodies of lambdas that the expression only
   creates. An expression with two or more operands that hold a draw site is
   reported with one of these classes:
     UNSEQUENCED  the operands of an arithmetic or comparison operator, two
                  arguments of one call, the arguments of a constructor in
                  parentheses: the compiler chooses the order
     SINCE_CXX17  an order that the language fixed in C++17 only: the right
                  side of an assignment before the left one, the operands of
                  << and >> and of a subscript from left to right, the called
                  object before the arguments
     SEQUENCED    &&, ||, the comma operator, ?: and a list in braces
     UNKNOWN      a kind of expression that the script has no rule for
   Statements and the declarators of one declaration are sequenced and are not
   reported.
3. It lists every full expression with two or more draw sites and the class of
   the worst place inside it (NESTED: no expression in it has two operands
   with a draw site; one draw is an argument of the other, which is
   sequenced).
4. What could hide a draw from 1 to 3 is reported as ESCAPE: a drawing
   function or lambda that is named without being called (handed to an
   algorithm, stored in a pointer), and a constructor that draws.
5. Every conversion of a floating-point value to an integer inside a drawing
   function is listed (CONVERSION): out of the range of the integer type its
   result is not defined and differs between x86-64 and arm64.
6. It counts the calls of uniform, chance and next that it reached per file,
   and the same calls found in the text of the file without its comments. The
   two numbers have to be equal: a call that the tree does not show (code
   behind a macro that expands to nothing, behind #if, in a template) would
   be missed.

Exit code 1 when a place is UNSEQUENCED, SINCE_CXX17 or UNKNOWN, when
something escapes, or when the counts of 6 differ; 0 otherwise.

--expect is the test of the script itself: the sources mark lines with a
comment "expect <CLASS>" at their end (tools/draw_order_planted.cc), and the
exit code is 0 when the scan reports exactly those lines of the marked files,
each with its class (ESCAPE and CONVERSION for the reports of 4 and 5).
"""

import argparse
import json
import os
import re
import subprocess
import sys

FILTERS = ["gprs", "(anonymous namespace)", "main"]
FUNCTION_KINDS = {
    "FunctionDecl",
    "CXXMethodDecl",
    "CXXConstructorDecl",
    "CXXDestructorDecl",
    "CXXConversionDecl",
}
CALL_KINDS = {
    "CallExpr",
    "CXXMemberCallExpr",
    "CXXOperatorCallExpr",
    "UserDefinedLiteral",
}
CONSTRUCT_KINDS = {"CXXConstructExpr", "CXXTemporaryObjectExpr"}
CAST_KINDS = {
    "ImplicitCastExpr",
    "CStyleCastExpr",
    "CXXStaticCastExpr",
    "CXXFunctionalCastExpr",
}
TRANSPARENT = {
    "ImplicitCastExpr",
    "ParenExpr",
    "ExprWithCleanups",
    "MaterializeTemporaryExpr",
    "CXXBindTemporaryExpr",
    "ConstantExpr",
}
ASSIGNMENTS = {
    "=",
    "+=",
    "-=",
    "*=",
    "/=",
    "%=",
    "<<=",
    ">>=",
    "&=",
    "|=",
    "^=",
}
LEFT_FIRST = {"<<", ">>", ".*", "->*"}
ALWAYS = {"&&", "||", ","}
RANK = {
    "NESTED": 0,
    "SEQUENCED": 1,
    "SINCE_CXX17": 2,
    "UNKNOWN": 3,
    "UNSEQUENCED": 4,
}
KEPT = {
    "id",
    "kind",
    "name",
    "mangledName",
    "inner",
    "opcode",
    "castKind",
    "referencedMemberDecl",
    "list",
    "_begin",
    "_end",
}


def is_expression(kind):
    return not (
        kind.endswith("Stmt")
        or kind.endswith("Decl")
        or kind.endswith("Attr")
        or kind.endswith("Type")
        or kind.endswith("Comment")
        or kind in ("CXXCtorInitializer", "TemplateArgument")
    )


def children(node):
    return [
        c for c in node.get("inner", ()) if isinstance(c, dict) and "kind" in c
    ]


def strip(node):
    while node.get("kind") in TRANSPARENT and children(node):
        node = children(node)[0]
    return node


def walk(node, into_lambdas):
    """The nodes below and including node; a lambda is one node unless into_lambdas."""
    stack = [node]
    while stack:
        n = stack.pop()
        yield n
        kids = children(n)
        if n.get("kind") == "LambdaExpr":
            if not into_lambdas:
                continue
            # The body is printed twice: inside the closure type and behind the captures.
            kids = [c for c in kids if c.get("kind") != "CompoundStmt"]
        stack.extend(reversed(kids))


def body_parts(function):
    return [
        c
        for c in children(function)
        if c.get("kind") in ("CompoundStmt", "CXXCtorInitializer")
    ]


class Locator:
    """Follows the file and the line as clang writes them: only when they change."""

    def __init__(self):
        self.file = None
        self.line = None

    def bare(self, loc):
        if "file" in loc:
            self.file = loc["file"]
        if "line" in loc:
            self.line = loc["line"]
        return (
            self.file,
            self.line,
            loc.get("offset", 0),
            loc.get("tokLen", 0),
        )

    def position(self, loc):
        if not loc:
            return None
        if "spellingLoc" in loc or "expansionLoc" in loc:
            at = None
            for key in ("spellingLoc", "expansionLoc"):
                if key in loc:
                    at = self.bare(loc[key])
            return at
        if "offset" not in loc:
            return None
        return self.bare(loc)

    def locate(self, root):
        """Give every node its begin and its end, and drop what the scan does not read."""
        stack = [root]
        while stack:
            n = stack.pop()
            if "loc" in n:
                self.position(n["loc"])
            if "range" in n:
                n["_begin"] = self.position(n["range"].get("begin", {}))
                n["_end"] = self.position(n["range"].get("end", {}))
            if "referencedDecl" in n:
                ref = n["referencedDecl"]
                n["_ref"] = (
                    ref.get("id"),
                    ref.get("kind"),
                    ref.get("name"),
                    ref.get("type", {}).get("qualType"),
                )
            if "type" in n:
                n["_type"] = n["type"].get("qualType", "?")
                n["_record"] = record_name(
                    n["type"].get("desugaredQualType") or n["_type"]
                )
            for key in [
                k for k in n if k not in KEPT and not k.startswith("_")
            ]:
                del n[key]
            stack.extend(reversed(children(n)))


def record_name(type_name):
    """The class that a type names, without its namespaces: const gprs::oracle::rng_t * -> rng_t."""
    name = re.sub(r"\b(const|volatile|struct|class)\b", "", type_name)
    name = name.replace("&", "").replace("*", "").strip()
    return name.split("::")[-1]


def dump(cxx, source, include, defines, name_filter):
    command = [cxx, "-std=c++17", "-fsyntax-only", "-I" + include]
    command += ["-D" + d for d in defines]
    command += [
        "-Xclang",
        "-ast-dump=json",
        "-Xclang",
        "-ast-dump-filter=" + name_filter,
        source,
    ]
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode != 0:
        sys.stderr.write(done.stderr[-2000:])
        sys.exit("draw_order_scan.py: %s failed on %s" % (cxx, source))
    roots = []
    decoder = json.JSONDecoder()
    text = done.stdout
    pos = 0
    while pos < len(text):
        brace = text.find("{", pos)
        newline = text.find("\n", pos)
        if brace < 0:
            break
        # Between two declarations clang prints a line "Dumping <name>:".
        if 0 <= newline < brace and text[pos:newline].strip():
            pos = newline + 1
            continue
        node, pos = decoder.raw_decode(text, brace)
        roots.append(node)
    return roots


def read_unit(cxx, source, include, defines, name_filter, root, tables):
    """The functions with a body in the project that one dump holds.

    The identifiers of the tree are those of one run of the compiler. A call
    that names a function of another dump of the same source file is resolved
    through `tables`: by name and type for a function, by class and name for a
    member function. Two functions that share them count as one, which can
    only add drawing functions.
    """
    unit = {
        "source": source,
        "key": {},
        "functions": {},
        "primitive": set(),
        "tables": tables,
    }
    locator = Locator()
    for top in dump(cxx, source, include, defines, name_filter):
        locator.locate(top)
        # A node and the class it is declared in.
        stack = [(top, None)]
        while stack:
            node, record = stack.pop()
            kind = node.get("kind")
            if kind in FUNCTION_KINDS and "id" in node:
                key = node.get("mangledName") or "%s:%s:%s" % (
                    source,
                    name_filter,
                    node["id"],
                )
                unit["key"][node["id"]] = key
                name = node.get("name")
                if name != "operator()":
                    tables["function"].setdefault(
                        (name, node.get("_type")), set()
                    ).add(key)
                if record:
                    tables["member"].setdefault((record, name), set()).add(key)
                    if record == "rng_t" and kind == "CXXMethodDecl":
                        unit["primitive"].add(key)
                at = node.get("_begin")
                inside = (
                    at
                    and at[0]
                    and os.path.realpath(at[0]).startswith(root + os.sep)
                )
                if body_parts(node) and inside:
                    unit["functions"][key] = node
            if kind in (
                "CXXRecordDecl",
                "ClassTemplateSpecializationDecl",
            ) and node.get("name"):
                record = node["name"]
            kids = children(node)
            if kind == "LambdaExpr":
                kids = [c for c in kids if c.get("kind") != "CompoundStmt"]
                record = None
            stack.extend((kid, record) for kid in reversed(kids))
    return unit


def callee(node, unit):
    """The keys of the functions that a call can name; empty for a call through a value."""
    if "_callee" in node:
        return node["_callee"]
    found = frozenset()
    kids = children(node)
    head = strip(kids[0]) if kids else {}
    if head.get("kind") == "MemberExpr" and "referencedMemberDecl" in head:
        if head["referencedMemberDecl"] in unit["key"]:
            found = frozenset([unit["key"][head["referencedMemberDecl"]]])
        else:
            base = children(head)
            record = base[0].get("_record") if base else None
            found = frozenset(
                unit["tables"]["member"].get((record, head.get("name")), ())
            )
    elif (
        head.get("kind") == "DeclRefExpr"
        and head.get("_ref", (None, None))[1] in FUNCTION_KINDS
    ):
        ref = head["_ref"]
        if ref[0] in unit["key"]:
            found = frozenset([unit["key"][ref[0]]])
        else:
            found = frozenset(
                unit["tables"]["function"].get((ref[2], ref[3]), ())
            )
    node["_callee"] = found
    return found


def operator_name(node):
    kids = children(node)
    if not kids:
        return ""
    name = strip(kids[0]).get("_ref", (None, None, "", None))[2] or ""
    return name[len("operator") :] if name.startswith("operator") else ""


def classify(node, drawing):
    """The class of an expression whose operands with a draw site have the indices `drawing`."""
    kind = node["kind"]
    if kind == "BinaryOperator":
        op = node.get("opcode", "")
        if op in ALWAYS:
            return "SEQUENCED"
        if op in ASSIGNMENTS or op in LEFT_FIRST:
            return "SINCE_CXX17"
        return "UNSEQUENCED"
    if kind == "CompoundAssignOperator":
        return "SINCE_CXX17"
    if kind in (
        "ConditionalOperator",
        "BinaryConditionalOperator",
        "InitListExpr",
    ):
        return "SEQUENCED"
    if kind in CONSTRUCT_KINDS:
        return "SEQUENCED" if node.get("list") else "UNSEQUENCED"
    if kind == "ArraySubscriptExpr":
        return "SINCE_CXX17"
    if kind == "CXXOperatorCallExpr":
        op = operator_name(node)
        if op == "()":
            arguments = [k for k in drawing if k >= 2]
            return "UNSEQUENCED" if len(arguments) >= 2 else "SINCE_CXX17"
        if op in ALWAYS or op in ASSIGNMENTS or op in LEFT_FIRST or op == "[]":
            return "SINCE_CXX17"
        return "UNSEQUENCED"
    if kind in ("CallExpr", "CXXMemberCallExpr", "UserDefinedLiteral"):
        arguments = [k for k in drawing if k >= 1]
        return "UNSEQUENCED" if len(arguments) >= 2 else "SINCE_CXX17"
    return "UNKNOWN"


def source_text(cache, at_begin, at_end):
    if (
        not at_begin
        or not at_end
        or at_begin[0] != at_end[0]
        or at_begin[0] is None
    ):
        return "?"
    path = at_begin[0]
    if path not in cache:
        with open(path, "rb") as f:
            cache[path] = f.read()
    text = cache[path][at_begin[2] : at_end[2] + at_end[3]].decode(
        "utf-8", "replace"
    )
    return " ".join(text.split())


def where(at, root):
    if not at or at[0] is None:
        return ("?", 0, 0)
    return (os.path.relpath(os.path.realpath(at[0]), root), at[1] or 0, at[2])


def show(position):
    return "%s:%d" % (position[0], position[1])


def text_draws(path):
    """Calls of uniform, chance and next in the text of a file, comments left out."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    count = 0
    for match in re.finditer(r"\b(?:uniform|chance|next)\s*\(", text):
        before = text[: match.start()].rstrip()
        # rng_t::uniform( is a definition and std::next( another function.
        if before.endswith("::"):
            continue
        # A type before the name: a declaration.
        word = re.search(r"[A-Za-z_0-9]+$", before)
        if word and word.group(0) not in (
            "return",
            "else",
            "throw",
            "case",
            "do",
        ):
            continue
        if before.endswith(("*", "&")) and re.search(
            r"[A-Za-z_0-9>]\s*[*&]+$", before
        ):
            continue
        count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cxx", default="c++")
    parser.add_argument("--define", action="append", default=[])
    parser.add_argument("--expect", action="store_true")
    parser.add_argument("sources", nargs="+")
    args = parser.parse_args()
    root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
    include = os.path.join(root, "include")

    units = []
    for source in args.sources:
        tables = {"function": {}, "member": {}}
        for name_filter in FILTERS:
            units.append(
                read_unit(
                    args.cxx,
                    source,
                    include,
                    args.define,
                    name_filter,
                    root,
                    tables,
                )
            )
    primitive = set()
    for unit in units:
        primitive |= unit["primitive"]
    if not primitive:
        sys.exit(
            "draw_order_scan.py: no member function of rng_t in the sources given"
        )

    # 1. The drawing functions, over all units.
    calls = {}
    for unit in units:
        for key, function in unit["functions"].items():
            found = calls.setdefault(key, set())
            for part in body_parts(function):
                for node in walk(part, False):
                    if node.get("kind") in CALL_KINDS:
                        found.update(callee(node, unit))
    drawing = set(primitive)
    changed = True
    while changed:
        changed = False
        for key, targets in calls.items():
            if key not in drawing and targets & drawing:
                drawing.add(key)
                changed = True

    cache = {}
    places = {}
    full = {}
    escapes = {}
    conversions = {}
    reached = {}
    names = {}

    for unit in units:
        memo = {}

        def sites_below(node):
            """Draw sites in the subtree of node, the bodies of lambdas left out."""
            if id(node) in memo:
                return memo[id(node)]
            count = 0
            for below in walk(node, False):
                if (
                    below.get("kind") in CALL_KINDS
                    and callee(below, unit) & drawing
                ):
                    count += 1
            memo[id(node)] = count
            return count

        def operands_with_draws(node):
            return [
                k
                for k, kid in enumerate(children(node))
                if sites_below(kid) > 0
            ]

        for key, function in unit["functions"].items():
            name = function.get("name", "?")
            if key in drawing:
                # By place: two tools have functions of one name.
                names[where(function.get("_begin"), root)] = "%s (%s)" % (
                    name,
                    show(where(function.get("_begin"), root)),
                )
                if function.get("kind") == "CXXConstructorDecl":
                    escapes[where(function.get("_begin"), root)] = (
                        "the constructor %s draws" % name
                    )
            called = set()
            bound = set()
            lambdas = {}
            for node in walk(function, True):
                kind = node.get("kind")
                kids = children(node)
                if kind in CALL_KINDS and kids:
                    called.add(id(strip(kids[0])))
                    if kind == "CXXOperatorCallExpr" and len(kids) >= 2:
                        if operator_name(node) == "()":
                            called.add(id(strip(kids[1])))
                if (
                    kind == "VarDecl"
                    and kids
                    and strip(kids[0]).get("kind") == "LambdaExpr"
                ):
                    bound.add(id(strip(kids[0])))
                    lambdas[node.get("id")] = strip(kids[0])
            for part in body_parts(function):
                # A node and whether its parent is an expression.
                stack = [(part, False)]
                while stack:
                    node, inside = stack.pop()
                    kind = node.get("kind", "")
                    position = where(node.get("_begin"), root)
                    if kind in CALL_KINDS and callee(node, unit) & primitive:
                        reached.setdefault(position[0], set()).add(position)
                    if kind == "DeclRefExpr" and id(node) not in called:
                        ref = node.get("_ref", (None, None, None, None))
                        named = unit["tables"]["function"].get(
                            (ref[2], ref[3]), ()
                        )
                        if ref[1] in FUNCTION_KINDS and (
                            unit["key"].get(ref[0]) in drawing
                            or set(named) & drawing
                        ):
                            escapes[position] = (
                                "the drawing function %s is named and not called"
                                % ref[2]
                            )
                        if ref[0] in lambdas and sites_in_lambda(
                            lambdas[ref[0]], unit, drawing
                        ):
                            escapes[position] = (
                                "the drawing lambda %s is named and not called"
                                % ref[2]
                            )
                    if (
                        kind in CAST_KINDS
                        and node.get("castKind") == "FloatingToIntegral"
                    ):
                        if key in drawing:
                            conversions[position] = "to %s in %s: %s" % (
                                node.get("_type", "?"),
                                name,
                                source_text(
                                    cache, node.get("_begin"), node.get("_end")
                                ),
                            )
                    if kind == "LambdaExpr":
                        if id(node) not in bound and sites_in_lambda(
                            node, unit, drawing
                        ):
                            escapes[position] = (
                                "a drawing lambda that no variable holds"
                            )
                        continue
                    expression = is_expression(kind)
                    if expression:
                        with_draws = operands_with_draws(node)
                        if len(with_draws) >= 2:
                            places[position] = (
                                classify(node, with_draws),
                                kind
                                + (
                                    " " + node["opcode"]
                                    if "opcode" in node
                                    else ""
                                ),
                                name,
                                source_text(
                                    cache, node.get("_begin"), node.get("_end")
                                ),
                            )
                        if not inside and sites_below(node) >= 2:
                            worst = "NESTED"
                            for below in walk(node, False):
                                below_kind = below.get("kind", "")
                                if (
                                    not is_expression(below_kind)
                                    or below_kind == "LambdaExpr"
                                ):
                                    continue
                                drawn = operands_with_draws(below)
                                if len(drawn) >= 2:
                                    cls = classify(below, drawn)
                                    if RANK[cls] > RANK[worst]:
                                        worst = cls
                            full[position] = (
                                worst,
                                sites_below(node),
                                name,
                                source_text(
                                    cache, node.get("_begin"), node.get("_end")
                                ),
                            )
                    for kid in reversed(children(node)):
                        stack.append((kid, expression))

    print("drawing functions and lambdas (%d):" % len(set(names.values())))
    for name in sorted(set(names.values())):
        print("  " + name)
    print()
    counts = {}
    print(
        "expressions with two or more operands that hold a draw site (%d):"
        % len(places)
    )
    for position in sorted(places):
        cls, kind, function, text = places[position]
        counts[cls] = counts.get(cls, 0) + 1
        print(
            "  %-11s %s  %s, in %s\n      %s"
            % (cls, show(position), kind, function, text)
        )
    print(
        "  by class: "
        + (", ".join("%s %d" % c for c in sorted(counts.items())) or "none")
    )
    print()
    counts_full = {}
    print("full expressions with two or more draw sites (%d):" % len(full))
    for position in sorted(full):
        cls, sites, function, text = full[position]
        counts_full[cls] = counts_full.get(cls, 0) + 1
        print(
            "  %-11s %s  %d sites, in %s\n      %s"
            % (cls, show(position), sites, function, text)
        )
    print(
        "  by class: "
        + (
            ", ".join("%s %d" % c for c in sorted(counts_full.items()))
            or "none"
        )
    )
    print()
    print("escapes (%d):" % len(escapes))
    for position in sorted(escapes):
        print("  ESCAPE %s  %s" % (show(position), escapes[position]))
    print()
    print(
        "conversions of a floating-point value to an integer in drawing functions (%d):"
        % len(conversions)
    )
    for position in sorted(conversions):
        print("  CONVERSION %s  %s" % (show(position), conversions[position]))
    print()
    print(
        "calls of uniform, chance and next per file: reached on the tree, found in the text"
    )
    differ = 0
    files = set(reached)
    for unit in units:
        files.add(os.path.relpath(os.path.realpath(unit["source"]), root))
    for path in sorted(files):
        in_text = text_draws(os.path.join(root, path))
        on_tree = len(reached.get(path, ()))
        if in_text == 0 and on_tree == 0:
            continue
        differ += in_text != on_tree
        print(
            "  %-44s %4d %4d%s"
            % (
                path,
                on_tree,
                in_text,
                "" if in_text == on_tree else "  DIFFER",
            )
        )
    bad = (
        counts.get("UNSEQUENCED", 0)
        + counts.get("SINCE_CXX17", 0)
        + counts.get("UNKNOWN", 0)
    )
    print()
    print(
        "RESULT: %d unsequenced, %d sequenced since C++17 only, %d unknown, %d escapes, "
        "%d files whose counts differ"
        % (
            counts.get("UNSEQUENCED", 0),
            counts.get("SINCE_CXX17", 0),
            counts.get("UNKNOWN", 0),
            len(escapes),
            differ,
        )
    )
    if args.expect:
        return expected(args.sources, root, places, escapes, conversions)
    return 1 if bad or escapes or differ else 0


def expected(sources, root, places, escapes, conversions):
    """Compare what was reported with the marks "expect <CLASS>" of the sources."""
    found = {}
    for position, place in places.items():
        found.setdefault(position[:2], set()).add(place[0])
    for position in escapes:
        found.setdefault(position[:2], set()).add("ESCAPE")
    for position in conversions:
        found.setdefault(position[:2], set()).add("CONVERSION")
    wanted = {}
    files = set()
    for source in sources:
        path = os.path.relpath(os.path.realpath(source), root)
        with open(source, encoding="utf-8") as f:
            for number, line in enumerate(f, 1):
                mark = re.search(r"// expect (\w+)\s*$", line)
                if mark:
                    wanted[(path, number)] = {mark.group(1)}
                    files.add(path)
    found = {key: value for key, value in found.items() if key[0] in files}
    differ = 0
    for key in sorted(set(wanted) | set(found)):
        if wanted.get(key) != found.get(key):
            differ += 1
            print(
                "  EXPECT %s:%d  marked %s, reported %s"
                % (
                    key[0],
                    key[1],
                    ",".join(sorted(wanted.get(key, ()))) or "nothing",
                    ",".join(sorted(found.get(key, ()))) or "nothing",
                )
            )
    print()
    print("EXPECT: %d marked lines, %d lines differ" % (len(wanted), differ))
    return 1 if differ or not wanted else 0


def sites_in_lambda(node, unit, drawing):
    """Whether the call operator of a lambda expression is a drawing function."""
    for below in walk(node, True):
        if (
            below.get("kind") == "CXXMethodDecl"
            and below.get("name") == "operator()"
        ):
            return unit["key"].get(below.get("id")) in drawing
    return False


if __name__ == "__main__":
    sys.exit(main())
