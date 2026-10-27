import argparse
import copy
import glob
import json
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from extraction.runtime import literal, parse


LANGUAGES = ("python", "javascript", "cpp", "rust")
VARIANTS = ("A", "B")


def mutate(value, seed):
    rng = random.Random(seed)
    if isinstance(value, bool):
        return [not value]
    if isinstance(value, int):
        return list(dict.fromkeys((value + 1, value - 1, 0, 1, -value, value * 2, value + seed % 11 + 1, abs(value) + seed % 13, seed % 31, -(seed % 13))))
    if isinstance(value, str):
        chars = "abcxyz012"
        altered = value[:]
        if altered:
            position = seed % len(altered)
            altered = altered[:position] + chars[seed % len(chars)] + altered[position + 1:]
        return list(dict.fromkeys((altered, value[::-1], value + chars[seed % len(chars)], value[1:], chars[seed % len(chars)] + value)))
    if isinstance(value, list):
        result = []
        if value:
            result.extend((value[1:], value[:-1], value[::-1]))
            position = seed % len(value)
            result.append([mutate(item, seed + index + 1)[0] if mutate(item, seed + index + 1) else item for index, item in enumerate(value)])
            item = value[position]
            changes = mutate(item, seed + 3)
            if changes:
                changed = copy.deepcopy(value)
                changed[position] = changes[0]
                result.append(changed)
        if not value or isinstance(value[0], (int, str)):
            result.extend((value + [rng.randint(-3, 8)], [rng.randint(-3, 8)] + value))
        elif isinstance(value[0], list):
            result.append(value + [copy.deepcopy(value[-1]) if value else []])
        elif isinstance(value[0], dict):
            result.append(value + [copy.deepcopy(value[-1]) if value else {}])
        return result
    if isinstance(value, dict):
        result = []
        for key in value:
            for changed in mutate(value[key], seed + len(key)):
                candidate = copy.deepcopy(value)
                candidate[key] = changed
                result.append(candidate)
                if len(result) >= 24:
                    return result
        return result
    return []


def mutate_for_type(value, description, seed):
    text = description.lower()
    if "'(' or ')'" in text and isinstance(value, str):
        candidates = [value + "(", value + ")", "(" + value, ")" + value, value + "()", "()" + value]
        candidates.extend(value[:index] + ("(" if char == ")" else ")") + value[index + 1:] for index, char in enumerate(value))
        return candidates
    if "lowercase" in text and isinstance(value, str):
        changed = value[:]
        if changed:
            index = seed % len(changed)
            changed = changed[:index] + chr(97 + seed % 26) + changed[index + 1:]
        return list(dict.fromkeys((changed, value[::-1], value + "a", value[1:], "a" + value)))
    if "lowercase" in text and isinstance(value, list):
        options = [value[1:], value + ["a"], value + ["ab"]]
        for index, word in enumerate(value):
            if isinstance(word, str):
                for changed in mutate_for_type(word, "lowercase string", seed + index):
                    candidate = copy.deepcopy(value)
                    candidate[index] = changed
                    options.append(candidate)
        return options
    if isinstance(value, list) and value and all(isinstance(row, list) for row in value):
        options = mutate(value, seed)
        for row_index, row in enumerate(value):
            for column_index, item in enumerate(row):
                if "0/1 int[][]" in text:
                    changes = [(item + 1) % 2]
                elif "only 0,1,2" in text:
                    changes = [(item + 1) % 3]
                else:
                    changes = mutate(item, seed + row_index * 7 + column_index + 1)
                for changed in changes:
                    candidate = copy.deepcopy(value)
                    candidate[row_index][column_index] = changed
                    options.append(candidate)
        return options
    return mutate(value, seed)


def valid_value(value, description):
    text = description.lower()
    if "string" in text and isinstance(value, str):
        if not isinstance(value, str) or not value.isascii():
            return False
        if "lowercase" in text and any(char not in "abcdefghijklmnopqrstuvwxyz" for char in value):
            return False
        if "'(' or ')'" in text and any(char not in "()" for char in value):
            return False
        return len(value) <= 18
    if "int" in text and not isinstance(value, (bool, list, dict)):
        if not isinstance(value, int) or abs(value) > 100000:
            return False
        if "positive int" in text and value <= 0:
            return False
        if "nonnegative int" in text and value < 0:
            return False
        if "0<=n<=70" in text and not 0 <= value <= 70:
            return False
        if "int32" in text and not -(2**31) <= value < 2**31:
            return False
        return True
    if isinstance(value, list):
        if "int[2][]" in text and any(not isinstance(row, list) or len(row) != 2 for row in value):
            return False
        if "int[2]" in text and "int[2][]" not in text and (len(value) != 2 or any(not isinstance(item, int) for item in value)):
            return False
        if "square" in text and any(not isinstance(row, list) or len(row) != len(value) for row in value):
            return False
        if "rectangular" in text and value and any(not isinstance(row, list) or len(row) != len(value[0]) for row in value):
            return False
        if "sorted" in text and "disjoint" not in text and all(isinstance(item, int) and not isinstance(item, bool) for item in value):
            if value != sorted(value):
                return False
        if "distinct" in text and all(isinstance(item, int) and not isinstance(item, bool) for item in value) and len(value) != len(set(value)):
            return False
        if "nonnegative int[]" in text and any(not isinstance(item, int) or item < 0 for item in value):
            return False
        if "positive int[]" in text and any(not isinstance(item, int) or item <= 0 for item in value):
            return False
        if "0/1 int[][]" in text and any(item not in (0, 1) for row in value for item in row):
            return False
        if "only 0,1,2" in text and any(item not in (0, 1, 2) for row in value for item in row):
            return False
        if "sorted disjoint int[2][]" in text:
            if any(start > end for start, end in value) or any(value[index - 1][1] >= value[index][0] for index in range(1, len(value))):
                return False
        if "ascii" in text and any(not isinstance(item, str) or not item.isascii() for item in value):
            return False
        return len(value) <= 12
    return True


def valid_case(task, case):
    fields = {item.split(":", 1)[0].strip(): item.split(":", 1)[1].strip() for item in task["input_types"]}
    if set(case) != set(fields) or not all(valid_value(case[key], kind) for key, kind in fields.items()):
        return False
    for key, value in case.items():
        kind = fields[key].lower()
        if "rectangular" in kind and value and any(len(row) != len(value[0]) for row in value):
            return False
        if "square" in kind and any(len(row) != len(value) for row in value):
            return False
    if task["task_id"] == "task_057":
        left, right = case["left"], case["right"]
        if left and right and len(left[0]) != len(right):
            return False
    if task["task_id"] == "task_061":
        grid = case["grid"]
        for point in (case["start"], case["goal"]):
            if len(point) != 2 or not grid or not grid[0] or not (0 <= point[0] < len(grid) and 0 <= point[1] < len(grid[0])):
                return False
    if task["task_id"] == "task_094":
        parent = case["parent"]
        if not parent or parent.count(-1) != 1 or any(value != -1 and not 0 <= value < len(parent) for value in parent):
            return False
        if any(parent[index] == index for index in range(len(parent)) if parent[index] != -1):
            return False
        for node in range(len(parent)):
            seen = set()
            current = node
            while current != -1:
                if current in seen:
                    return False
                seen.add(current)
                current = parent[current]
    if task["task_id"] == "task_097" and len(case["weights"]) != len(case["values"]):
        return False
    if task["task_id"] in {"task_072"}:
        for name in ("left", "right"):
            ranges = case[name]
            if any(start > end for start, end in ranges) or any(ranges[i - 1][1] >= ranges[i][0] for i in range(1, len(ranges))):
                return False
    return True


def candidate_cases(task):
    cases = []
    seen = set()
    for item in task["verified_examples"]:
        value = item["input"]
        key = json.dumps(value, sort_keys=True, separators=(",", ":"))
        if key not in seen:
            cases.append({"input": value, "output": item["output"], "verified_example": True})
            seen.add(key)
    for seed in range(1, 400):
        for key, value in task["verified_examples"][seed % 2]["input"].items():
            description = next(item.split(":", 1)[1].strip() for item in task["input_types"] if item.split(":", 1)[0].strip() == key)
            for changed in mutate_for_type(value, description, seed):
                candidate = copy.deepcopy(task["verified_examples"][seed % 2]["input"])
                candidate[key] = changed
                encoded = json.dumps(candidate, sort_keys=True, separators=(",", ":"))
                if encoded in seen or not valid_case(task, candidate):
                    continue
                seen.add(encoded)
                cases.append({"input": candidate, "output": None, "verified_example": False})
                if len(cases) >= 48:
                    return cases
    return cases


def rename(code, language, name):
    return re.sub(r"\bsolve\b", name, code)


def canonical(value, output_type):
    fields = re.findall(r"([A-Za-z_][A-Za-z_0-9]*):", output_type)
    if fields and isinstance(value, list) and len(fields) == len(value):
        return dict(zip(fields, value))
    if isinstance(value, list):
        return [canonical(item, output_type) for item in value]
    if isinstance(value, dict):
        return {key: canonical(item, output_type) for key, item in value.items()}
    return value


def execute_python(programs, cases, task):
    sources = [rename(item["code"], "python", f"solve{index}") for index, item in enumerate(programs)]
    fields = [item.split(":", 1)[0].strip() for item in task["input_types"]]
    namespace = {}
    exec("\n".join(sources), namespace)
    rows = []
    for case in cases:
        row = []
        for index in range(len(programs)):
            try:
                result = namespace[f"solve{index}"](*(case["input"][field] for field in fields))
                row.append(canonical(result, task["output_type"]))
            except Exception:
                row.append("ERROR")
        rows.append(row)
    return rows


def cpp_support():
    return r'''#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <queue>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
using namespace std;
std::string quote(const std::string& s){std::string r="\"";for(char c:s){if(c=='\\'||c=='\"'){r+='\\';r+=c;}else if(c=='\n')r+="\\n";else if(c=='\r')r+="\\r";else if(c=='\t')r+="\\t";else r+=c;}return r+"\"";}
template<class T,class A> std::string emit(const std::vector<T,A>&);
template<class T,size_t N> std::string emit(const std::array<T,N>&);
template<class T> std::string emit(const std::optional<T>&);
template<class A,class B> std::string emit(const std::pair<A,B>&);
template<class... T> std::string emit(const std::tuple<T...>&);
template<class T> std::enable_if_t<std::is_same_v<T,bool>,std::string> emit(const T& v){return v?"true":"false";}
template<class T> std::enable_if_t<std::is_integral_v<T>&&!std::is_same_v<T,bool>,std::string> emit(const T& v){return std::to_string(v);}
template<class T> std::enable_if_t<std::is_floating_point_v<T>,std::string> emit(const T& v){std::ostringstream s;s.precision(17);s<<v;return s.str();}
inline std::string emit(const std::string& v){return quote(v);} inline std::string emit(const char* v){return quote(v);}
template<class T,class A> std::string emit(const std::vector<T,A>& v){std::string s="[";for(size_t i=0;i<v.size();++i){if(i)s+=",";s+=emit(static_cast<T>(v[i]));}return s+"]";}
template<class T,size_t N> std::string emit(const std::array<T,N>& v){std::string s="[";for(size_t i=0;i<N;++i){if(i)s+=",";s+=emit(v[i]);}return s+"]";}
template<class T> std::string emit(const std::optional<T>& v){return v?emit(*v):"null";}
template<class A,class B> std::string emit(const std::pair<A,B>& v){return "["+emit(v.first)+","+emit(v.second)+"]";}
template<class T,size_t... I> std::string emit_tuple(const T& v,std::index_sequence<I...>){std::string s="[";((s+=(I?",":"")+emit(std::get<I>(v))),...);return s+"]";}
template<class... T> std::string emit(const std::tuple<T...>& v){return emit_tuple(v,std::index_sequence_for<T...>{});}
'''


def rust_support():
    return r'''use std::fmt::Write;
trait Emit{fn emit(&self)->String;}
macro_rules! nums{($($t:ty),*)=>{$(impl Emit for $t{fn emit(&self)->String{self.to_string()}})*}}
nums!(i8,i16,i32,i64,i128,isize,u8,u16,u32,u64,u128,usize,f32,f64);
impl Emit for bool{fn emit(&self)->String{self.to_string()}}
impl Emit for String{fn emit(&self)->String{let mut s=String::from("\"");for c in self.chars(){match c{'\\'=>s.push_str("\\\\"),'\"'=>s.push_str("\\\""),'\n'=>s.push_str("\\n"),'\r'=>s.push_str("\\r"),'\t'=>s.push_str("\\t"),_=>s.push(c)}}s.push('\"');s}}
impl<T:Emit> Emit for Option<T>{fn emit(&self)->String{match self{Some(v)=>v.emit(),None=>"null".to_string()}}}
impl<T:Emit> Emit for Vec<T>{fn emit(&self)->String{format!("[{}]",self.iter().map(|x|x.emit()).collect::<Vec<_>>().join(","))}}
impl<T:Emit,const N:usize> Emit for [T;N]{fn emit(&self)->String{format!("[{}]",self.iter().map(|x|x.emit()).collect::<Vec<_>>().join(","))}}
impl<A:Emit,B:Emit> Emit for (A,B){fn emit(&self)->String{format!("[{},{}]",self.0.emit(),self.1.emit())}}
impl<A:Emit,B:Emit,C:Emit> Emit for (A,B,C){fn emit(&self)->String{format!("[{},{},{}]",self.0.emit(),self.1.emit(),self.2.emit())}}
impl<A:Emit,B:Emit,C:Emit,D:Emit> Emit for (A,B,C,D){fn emit(&self)->String{format!("[{},{},{},{}]",self.0.emit(),self.1.emit(),self.2.emit(),self.3.emit())}}
'''


def run_language(language, programs, cases, task, directory):
    fields = [item.split(":", 1)[0].strip() for item in task["input_types"]]
    sources = [rename(item["code"], language, f"solve{index}") for index, item in enumerate(programs)]
    if language == "python":
        return execute_python(programs, cases, task)
    if language == "javascript":
        rows = []
        for case in cases:
            calls = []
            for index in range(len(programs)):
                args = ",".join(json.dumps(case["input"][field], ensure_ascii=True) for field in fields)
                calls.append(f"(()=>{{try{{return solve{index}({args})}}catch(e){{return 'ERROR'}}}})()")
            rows.append("[" + ",".join(calls) + "]")
        source = "\n".join(sources) + "\nconsole.log(JSON.stringify([" + ",".join(rows) + "]));\n"
        path = Path(directory) / "run.js"
        path.write_text(source)
        return json.loads(subprocess.check_output(["node", str(path)], text=True, timeout=60))
    if language == "cpp":
        body = cpp_support() + "\n".join(sources) + "\nint main(){std::cout<<\"[\";"
        for case_index, case in enumerate(cases):
            body += ("if(" + str(case_index) + ")std::cout<<\",\";") + "std::cout<<\"[\";"
            for index, program in enumerate(programs):
                kinds = parse(program["code"], language)[1]
                args = ",".join(literal(case["input"][field], language, kind) for field, kind in zip(fields, kinds))
                body += ("if(" + str(index) + ")std::cout<<\",\";")
                body += f"try{{std::cout<<emit(solve{index}({args}));}}catch(...){{std::cout<<\"ERROR\";}}"
            body += "std::cout<<\"]\";"
        body += "std::cout<<\"]\";}"
        source = Path(directory) / "run.cpp"
        binary = Path(directory) / "run_cpp"
        source.write_text(body)
        subprocess.run(["g++", "-std=c++17", "-O0", str(source), "-o", str(binary)], check=True, capture_output=True, text=True, timeout=90)
        return json.loads(subprocess.check_output([str(binary)], text=True, timeout=60))
    modules = []
    for index, source_text in enumerate(sources):
        source_text = re.sub(rf"\b(?:pub(?:\([^)]*\))?\s+)?fn\s+solve{index}\b", f"pub fn solve{index}", source_text, count=1)
        modules.append(f"mod p{index}{{\n{source_text}\n}}")
    body = rust_support() + "\n".join(modules) + "\nfn main(){print!(\"[\");"
    for case_index, case in enumerate(cases):
        body += (f"if {case_index}>0{{print!(\",\");}}print!(\"[\");")
        for index, program in enumerate(programs):
            kinds = parse(program["code"], language)[1]
            args = ",".join(literal(case["input"][field], language, kind) for field, kind in zip(fields, kinds))
            body += f"if {index}>0{{print!(\",\");}}match std::panic::catch_unwind(std::panic::AssertUnwindSafe(||p{index}::solve{index}({args}))){{Ok(v)=>print!(\"{{}}\",v.emit()),Err(_)=>print!(\"\\\"ERROR\\\"\")}}"
        body += "print!(\"]\");"
    body += "print!(\"]\");}"
    source = Path(directory) / "run.rs"
    binary = Path(directory) / "run_rust"
    source.write_text(body)
    subprocess.run(["rustc", "--edition=2021", "-Awarnings", str(source), "-o", str(binary)], check=True, capture_output=True, text=True, timeout=90)
    return json.loads(subprocess.check_output([str(binary)], text=True, timeout=60))


def validate(task, programs, cases):
    with tempfile.TemporaryDirectory() as directory:
        outputs = {language: run_language(language, programs[language], cases, task, directory) for language in LANGUAGES}
    reference = outputs["python"]
    for case_index, case in enumerate(cases):
        expected = case.get("output")
        row = []
        for language in LANGUAGES:
            row.extend(canonical(item, task["output_type"]) for item in outputs[language][case_index])
        if "ERROR" in row or any(item != row[0] for item in row[1:]):
            return False, None
        if expected is not None and canonical(row[0], task["output_type"]) != canonical(expected, task["output_type"]):
            return False, None
        case["output"] = canonical(row[0], task["output_type"])
        case["validation"] = "all_16_programs_agree; verified_example oracle" if expected is not None else "all_16_programs_agree"
    return True, cases


def validate_many(task, programs, cases):
    if not cases:
        return []
    try:
        ok, checked = validate(task, programs, cases)
    except (subprocess.SubprocessError, OSError, ValueError, json.JSONDecodeError):
        ok, checked = False, None
    if ok:
        return checked
    if len(cases) == 1:
        return []
    middle = len(cases) // 2
    return validate_many(task, programs, cases[:middle]) + validate_many(task, programs, cases[middle:])


def collect(root, output, start_task, end_task):
    root = Path(root)
    contracts = json.loads((root / "tasks.json").read_text())["tasks"]
    selected = [task for task in contracts if start_task <= int(task["task_id"][-3:]) <= end_task]
    destination = Path(output)
    result = json.loads(destination.read_text()) if destination.exists() else {"dataset": "data", "validation": "All 16 implementations are executed for each input; first two verified examples are checked against stored expected outputs; generated calls require unanimous output agreement.", "tasks": {}}
    destination.parent.mkdir(parents=True, exist_ok=True)
    for task in selected:
        if task["task_id"] in result["tasks"]:
            continue
        candidates = candidate_cases(task)
        programs = {}
        for language in LANGUAGES:
            programs[language] = []
            for algorithm in sorted(glob.glob(str(root / "programs" / task["task_id"] / "*"))):
                for variant in VARIANTS:
                    path = Path(algorithm) / language / f"{variant}.json"
                    programs[language].append(json.loads(path.read_text()))
        accepted = []
        for offset in range(0, len(candidates), 8):
            accepted.extend(validate_many(task, programs, candidates[offset:offset + 8]))
            if len(accepted) >= 8:
                break
        if len(accepted) < 8:
            raise RuntimeError(f"{task['task_id']} only has {len(accepted)} validated distinct inputs; last error: {locals().get('last_error', 'candidate consensus failed')}")
        slots = {}
        chosen = accepted[:8]
        for index, language in enumerate(LANGUAGES):
            for variant_index, variant in enumerate(VARIANTS):
                case = chosen[index * 2 + variant_index]
                slots[f"{language}_{variant}"] = {"case_index": index * 2 + variant_index, "input": case["input"], "output": case["output"], "validation": case["validation"]}
        result["tasks"][task["task_id"]] = {"task_name": task["name"], "slots": slots}
        destination.write_text(json.dumps(result, indent=2, ensure_ascii=True) + "\n")
        print(f"validated {task['task_id']} inputs=8 slots=8", flush=True)
    destination.write_text(json.dumps(result, indent=2, ensure_ascii=True) + "\n")
    print(f"saved {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data")
    parser.add_argument("--output", default="data/call_inputs.json")
    parser.add_argument("--start-task", type=int, default=1)
    parser.add_argument("--end-task", type=int, default=100)
    args = parser.parse_args()
    collect(args.dataset, args.output, args.start_task, args.end_task)


if __name__ == "__main__":
    main()
