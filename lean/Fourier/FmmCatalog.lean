import Fourier.FmmGuardSites

/-!
# From the signed mass array to two launch dictionaries
The arrays preserve the input order. Masking the charge sign separates
rows and columns. There is one public star and zero mass in the padding.
-/

namespace Fourier.Fmm
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Compare Arithmetic.Cordic
open FiniteExterior

structure Catalog (a : Plan) (n k h : ℕ) where
  P : Program n k
  z : Fin (n+k)
  one : Fin (n+k)
  coord : Fin (2^h) → Word a.d (n+k)
  sign : Fin (2^h) → Fin (n+k)
  mass : Fin (2^h) → Word a.R (n+k)

namespace Catalog
variable {a : Plan} {n k h : ℕ} (C : Catalog a n k h)

def batch : Arithmetic.Batch (Fin a.R) n k where
  endAt _ l := l+3*a.R
  ge _ _ := Nat.le_add_right _ _
  make i _ e Q :=
    let t := Mark.Pairs.slot h i
    let zero : Word a.R _ := fun _ => lift e C.z
    let m := lift e ∘ C.mass t
    let u := selectWord Q (lift e (C.sign t)) a.R (if i < 2^h then m else zero)
      (if i < 2^h then zero else m)
    ⟨u.program,u.digits⟩
  keeps _ _ _ _ := select_keeps _ _ _ _

def compiled := C.batch.compile C.P C.z (2^(h+1))

theorem ge : k ≤ C.batch.size (2^(h+1)) := C.batch.size_ge _
theorem keeps : Keeps C.P C.compiled.tape := C.batch.compile_keeps _ _ _
theorem price : C.batch.size (2^(h+1)) ≤ k+2^(h+1)*(3*a.R) :=
  C.batch.size_le (fun _ _ _ => le_rfl)

def block (i : ℕ) : Word a.R (n+C.batch.size (2^(h+1))) := fun j => C.compiled.output (i,j)

theorem compiled_at (x : Bits n) (hz : C.P.values x C.z = false) (i : ℕ) (hi : i < 2^(h+1)) :
    read C.compiled.tape (C.block i) x =
      if C.P.values x (C.sign (Mark.Pairs.slot h i)) = decide (i < 2^h) then
        read C.P (C.mass (Mark.Pairs.slot h i)) x else 0 := by
  let spec := fun i (v : Bits a.R) =>
    value v = if C.P.values x (C.sign (Mark.Pairs.slot h i)) = decide (i < 2^h)
      then read C.P (C.mass (Mark.Pairs.slot h i)) x else 0
  refine C.batch.compile_correct C.P C.z x spec ?_ i hi
  intro j _ l e Q keep
  let t := Mark.Pairs.slot h j
  let zero : Word a.R (n+l) := fun _ => lift e C.z
  let m := lift e ∘ C.mass t
  have zer : read Q zero x = 0 := read_zeros _ _ _ ((keep.use e x _).trans hz) _
  have num : read Q m x = read C.P (C.mass t) x := keep.read e x _
  refine (select_read Q (lift e (C.sign t)) (if j < 2^h then m else zero)
    (if j < 2^h then zero else m) x).trans ?_
  rw [keep.use]
  change _ = if C.P.values x (C.sign t) = decide (j < 2^h) then read C.P (C.mass t) x else 0
  by_cases h' : j < 2^h <;> cases hf : C.P.values x (C.sign t) <;> simp [h',num,zer]

def star (h : ℕ) : Fin (2^(h+1)) :=
  ⟨2^h,by rw [pow_succ]; have e : 0 < 2^h := pow_pos (by decide) _; omega⟩

def label (i : Fin (2^(h+1))) : Word (a.d+1) (n+C.batch.size (2^(h+1))) :=
  if hi : i.val < 2^h then
    Rect.mark (lift C.ge ∘ C.coord ⟨i.val,hi⟩) (lift C.ge C.z)
  else Rect.mark (fun _ => lift C.ge C.z) (lift C.ge C.one)

def amount (side : Bool) (i : Fin (2^(h+1))) : Word a.R (n+C.batch.size (2^(h+1))) :=
  if i.val < 2^h then C.block (if side then i.val else 2^h+i.val)
  else if !side && i == star h then literal (lift C.ge C.z) (lift C.ge C.one) a.R (2^a.B)
  else fun _ => lift C.ge C.z

def bank (side : Bool) (request future : Fin (2^(h+1)) → Word (a.d+1) (n+k)) :
    Rect.Bank n (C.batch.size (2^(h+1))) (h+1) a.d a.R :=
  ⟨⟨C.compiled.tape,lift C.ge C.z,lift C.ge C.one,C.label,C.amount side,
    fun i => lift C.ge ∘ request i⟩,fun i => lift C.ge ∘ future i⟩

def raw (h : ℕ) : Fin (2^h) ↪ Fin (2^(h+1)) :=
  ⟨Gather.src,fun _ _ e => Fin.ext (congrArg (@Fin.val (2^(h+1))) e)⟩

theorem ordinary (x : Bits n) (hz : C.P.values x C.z = false) (side : Bool) (i : Fin (2^h)) :
    read C.compiled.tape (C.amount side (raw h i)) x =
      if C.P.values x (C.sign i) = side then read C.P (C.mass i) x else 0 := by
  have a : Mark.Pairs.slot h i.val = i := Fin.ext (Nat.mod_eq_of_lt i.isLt)
  have b : Mark.Pairs.slot h (2^h+i.val) = i :=
    Fin.ext (by simp [Mark.Pairs.slot, Nat.add_mod_left,Nat.mod_eq_of_lt i.isLt])
  have lt : (raw h i).val < 2^h := i.isLt
  rw [amount,if_pos lt]
  cases side
  · change read _ (C.block (2^h+i.val)) _ = _
    rw [compiled_at C x hz _ (by rw [pow_succ]; omega),b]
    simp
  · change read _ (C.block i.val) _ = _
    rw [compiled_at C x hz i.val (raw h i).isLt,a,decide_eq_true i.isLt]

theorem source (x : Bits n) (hz : C.P.values x C.z = false) (i : Fin (2^h)) :
    C.compiled.tape.values x ∘ C.label (raw h i) =
      Rect.address a.d (some (read C.P (C.coord i) x)) := by
  have lt : (raw h i).val < 2^h := i.isLt
  rw [label,dif_pos lt]
  exact (Rect.mark_eq _ _ _ _ (C.keeps.read C.ge x (C.coord i))).trans
    (by rw [C.keeps.use,hz]; rfl)

theorem star_label (x : Bits n) (hz : C.P.values x C.z = false) (ho : C.P.values x C.one = true) :
    C.compiled.tape.values x ∘ C.label (star h) = Rect.address a.d none := by
  rw [label,dif_neg (show ¬ (star h).val < 2^h from lt_irrefl _)]
  refine (Rect.mark_eq _ _ _ _ (read_zeros _ _ _ ((C.keeps.use C.ge x _).trans hz) a.d)).trans ?_
  rw [C.keeps.use,ho]; rfl

theorem star_weight (x : Bits n) (hz : C.P.values x C.z = false) (ho : C.P.values x C.one = true) :
    read C.compiled.tape (C.amount false (star h)) x = 2^a.B := by
  rw [amount,if_neg (show ¬ (star h).val < 2^h from lt_irrefl _),if_pos (by simp)]
  exact read_literal _ _ _ _ ((C.keeps.use C.ge x _).trans hz)
    ((C.keeps.use C.ge x _).trans ho) _ _ (Nat.pow_lt_pow_right (by decide) (by unfold Plan.R; omega))

theorem padding (x : Bits n) (hz : C.P.values x C.z = false) (side : Bool)
    (i : Fin (2^(h+1))) (hi : 2^h ≤ i.val) (extra : side = true ∨ i ≠ star h) :
    read C.compiled.tape (C.amount side i) x = 0 := by
  rw [amount,if_neg hi.not_gt,if_neg]
  · exact read_zeros _ _ _ ((C.keeps.use C.ge x _).trans hz) _
  · rcases extra with e|e <;> simp [e]

end Catalog
end Fourier.Fmm
