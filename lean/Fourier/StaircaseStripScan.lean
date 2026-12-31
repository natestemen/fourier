import Fourier.StaircaseStripAdd

/-!
# Linear scans of the mass bank

All records are visited in public order, including the auxiliary pole
and the unused tail. A second scan can read the original fields at
their unchanged addresses and retains the first result.
-/

namespace Fourier.Staircase.Peel
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic

structure Scan (n k d w t : ℕ) where
  P : Program n k
  z : Fin (n+k)
  sign : Fin t → Fin (n+k)
  coord : Fin t → Word d (n+k)
  weight : Fin t → Word w (n+k)

namespace Scan
variable {n k d w t : ℕ} (A : Scan n k d w t) (v : Word d (n+k)) (b : ℕ)

def finish (k d w : ℕ) : ℕ → ℕ
  | 0 => k
  | j+1 => Deposit.endAt (finish k d w j) d w

theorem ge (k d w j : ℕ) : k ≤ finish k d w j := by
  induction j with
  | zero => exact le_rfl
  | succ j ih => exact ih.trans Deposit.ge

theorem cost (k d w j : ℕ) :
    finish k d w j ≤ k + j*(32*(w+d+1)^2) := by
  induction j with
  | zero => simp [finish]
  | succ j ih =>
    rw [finish,Nat.succ_mul,← Nat.add_assoc]
    exact Deposit.size.trans (Nat.add_le_add_right ih _)

def run : (is : List (Fin t)) → Bundle n (finish k d w is.length) (w+d)
  | [] => ⟨A.P,fun _ => A.z⟩
  | i::is =>
    let r := run is
    let l := ge k d w is.length
    let p := Deposit.step r.program (lift l A.z) (lift l (A.sign i))
      (lift l ∘ A.coord i) (lift l ∘ v) (lift l ∘ A.weight i) b r.digits
    ⟨p.program,p.digits⟩

theorem keeps (is : List (Fin t)) : Keeps A.P (A.run v b is).program := by
  induction is with
  | nil => exact keeps_refl _
  | cons i is ih => exact ih.trans (Deposit.keeps _ _ _ _ _ _ _ _) (ge k d w _)

def query (x : Bits n) (i : Fin t) :=
  Deposit.payload (A.P.values x (A.sign i)) (A.P.values x ∘ A.coord i)
    (A.P.values x ∘ v) (A.P.values x ∘ A.weight i) b

theorem correct (x : Bits n) (hz : A.P.values x A.z = false) (is : List (Fin t)) :
    (A.run v b is).number x ≡ (is.map (A.query v b x)).sum [MOD 2^(w+d)] := by
  induction is with
  | nil =>
    change read A.P (fun _ : Fin (w+d) => A.z) x ≡ 0 [MOD 2^(w+d)]
    rw [read_zeros _ _ _ hz]
  | cons i is ih =>
    let r := A.run v b is
    let l := ge k d w is.length
    have keep : Keeps A.P r.program := A.keeps v b is
    have use {j : ℕ} (a : Word j (n+k)) :
        r.program.values x ∘ (lift l ∘ a) = A.P.values x ∘ a :=
      funext fun _ => keep.use l _ _
    rw [List.map_cons,List.sum_cons,add_comm (A.query v b x i)]
    apply Nat.ModEq.trans (Deposit.correct r.program (lift l A.z) (lift l (A.sign i))
      (lift l ∘ A.coord i) (lift l ∘ v) (lift l ∘ A.weight i) b r.digits x
      ((keep.use _ x A.z).trans hz))
    rw [keep.use,use,use,use]
    exact ih.add (Nat.ModEq.refl _)

abbrev last (k d w t : ℕ) := finish k d w (List.finRange t).length
theorem bound (k d w t : ℕ) :
    last k d w t ≤ k + t*(32*(w+d+1)^2) := by
  rw [last,List.length_finRange]
  exact cost _ _ _ _

def full := A.run v b (List.finRange t)

theorem value (x : Bits n) (hz : A.P.values x A.z = false) (u : ℕ)
    (eq : ∑ i, A.query v b x i = u) (small : u < 2^(w+d)) :
    (A.full v b).number x = u := by
  have e := A.correct v b x hz (List.finRange t)
  rw [← List.ofFn_eq_map,List.sum_ofFn,eq] at e
  exact e.eq_of_lt_of_lt (Compare.value_lt _) small

def extra : Scan n (last k d w t) d w t where
  P := (A.full v b).program
  z := lift (ge _ _ _ _) A.z
  sign := lift (ge _ _ _ _) ∘ A.sign
  coord i := lift (ge _ _ _ _) ∘ A.coord i
  weight i := lift (ge _ _ _ _) ∘ A.weight i

theorem next (u : Word d (n+k)) (l : ℕ) (x : Bits n) :
    (A.extra v b).query (lift (ge _ _ _ _) ∘ u) l x = A.query u l x := by
  have keep : Keeps A.P (A.full v b).program := A.keeps _ _ _
  have use {j : ℕ} (a : Word j (n+k)) :
      (A.full v b).program.values x ∘ (lift (ge k d w (List.finRange t).length) ∘ a) =
        A.P.values x ∘ a := funext fun _ => keep.use _ _ _
  funext i
  simp only [query,extra,Function.comp_apply,keep.use,use]

end Scan
end Fourier.Staircase.Peel
