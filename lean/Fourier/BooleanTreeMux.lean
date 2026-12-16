import Fourier.BooleanBatch

/-!
# Binary multiplexing of a public array of wire selections

A balanced tree is compiled down to bitwise Boolean operations, including
the zero-bit address case. The cost is three instructions per word bit at
each internal vertex. Entries may overlap or refer to an earlier tape.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic.Multiplex
variable {n k b g m : ℕ}

def last (b : ℕ) : ℕ → ℕ → ℕ
  | 0,k => k
  | g+1,k => last b g (last b g k)+3*b

theorem ge (b g k : ℕ) : k ≤ last b g k := by
  induction g generalizing k with
  | zero => exact le_rfl
  | succ g ih => exact (ih k).trans ((ih _).trans (Nat.le_add_right _ _))

theorem price (b g k : ℕ) : last b g k + 3*b = k + 2^g*(3*b) := by
  induction g generalizing k with
  | zero => simp [last]
  | succ g ih =>
    rw [last,ih,pow_succ]
    have e := ih k
    linarith

def pick (g : ℕ) {k : ℕ} (P : Program n k) (a : Word g (n+k))
    (f : ℕ → Word b (n+k)) : Bundle n (last b g k) b :=
  match g with
  | 0 => ⟨P,f 0⟩
  | g+1 =>
    let u := pick g P (a ∘ Fin.castSucc) f
    let e := ge b g k
    let v := pick g u.program (lift e ∘ (a ∘ Fin.castSucc)) (fun i => lift e ∘ f (i+2^g))
    let h := ge b g (last b g k)
    selectWord v.program (lift (e.trans h) (a (Fin.last _))) b v.digits (lift h ∘ u.digits)

theorem keeps (g : ℕ) (P : Program n k) (a : Word g (n+k)) (f : ℕ → Word b (n+k)) :
    Keeps P (pick g P a f).program := by
  induction g generalizing k with
  | zero => exact keeps_refl _
  | succ g ih =>
    rw [pick]
    exact ((ih P _ _).trans (ih _ _ _) (ge _ _ _)).trans
      (select_keeps _ _ _ _) ((ge _ _ _).trans (ge _ _ _))

theorem correct (g : ℕ) (P : Program n k) (a : Word g (n+k)) (f : ℕ → Word b (n+k))
    (x : Bits n) : (pick g P a f).number x = read P (f (read P a x)) x := by
  induction g generalizing k with
  | zero => rfl
  | succ g ih =>
    let u := pick g P (a ∘ Fin.castSucc) f
    let e := ge b g k
    let v := pick g u.program (lift e ∘ (a ∘ Fin.castSucc)) (fun i => lift e ∘ f (i+2^g))
    let h := ge b g (last b g k)
    have ku : Keeps P u.program := keeps _ _ _ _
    have kv : Keeps u.program v.program := keeps _ _ _ _
    have eq : read P a x = read P (a ∘ Fin.castSucc) x +
        2^g*(P.values x (a (Fin.last _))).toNat := value_last _
    have one : read v.program v.digits x = read P (f (read P (a ∘ Fin.castSucc) x+2^g)) x := by
      change v.number x = _
      rw [show v = _ from rfl,ih,ku.read,ku.read]
    have zero : read v.program (lift h ∘ u.digits) x = read P (f (read P (a ∘ Fin.castSucc) x)) x :=
      (kv.read h x _).trans (ih P _ _)
    change (selectWord v.program (lift (e.trans h) (a (Fin.last _))) b v.digits
      (lift h ∘ u.digits)).number x = _
    rw [select_read,(ku.trans kv e).use,one,zero,eq]
    cases P.values x (a (Fin.last _)) <;> simp

structure Table (n k g b : ℕ) where
  P : Program n k
  z : Fin (n+k)
  address : ℕ → Word g (n+k)
  words : ℕ → ℕ → Word b (n+k)

namespace Table
variable (T : Table n k g b)

def batch : Batch (Fin b) n k where
  endAt _ := last b g
  ge _ := Multiplex.ge b g
  make i _ e Q :=
    let u := pick g Q (lift e ∘ T.address i) (fun j => lift e ∘ T.words i j)
    ⟨u.program,u.digits⟩
  keeps _ _ _ _ := Multiplex.keeps _ _ _ _

def run (m : ℕ) := T.batch.compile T.P T.z m

theorem keeps (m : ℕ) : Keeps T.P (T.run m).tape := Batch.compile_keeps _ _ _ _
theorem ge (m : ℕ) : k ≤ T.batch.size m := Batch.size_ge _ _
theorem price (m : ℕ) : T.batch.size m ≤ k+m*(2^g*(3*b)) :=
  Batch.size_le _ (fun _ _ l => (Nat.le_add_right _ _).trans (Multiplex.price b g l).le)

theorem query (x : Bits n) (i : ℕ) (hi : i < m) :
    read (T.run m).tape (fun j => (T.run m).output (i,j)) x =
      read T.P (T.words i (read T.P (T.address i) x)) x := by
  let spec := fun (i : ℕ) (v : Bits b) =>
    Compare.value v = read T.P (T.words i (read T.P (T.address i) x)) x
  refine T.batch.compile_correct T.P T.z x spec ?_ i hi
  intro j _ l e Q h
  exact (correct g Q (lift e ∘ T.address j) (fun r => lift e ∘ T.words j r) x).trans
    (by rw [h.read,h.read])

end Table
end Fourier.CliffordT.Boolean.Arithmetic.Multiplex
