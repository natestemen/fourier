import Fourier.StaircaseGap
import Fourier.StaircaseRoutingSwitch

/-!
# Extracting the order bit reversibly

The input positions can be anywhere on the data tape. Each bit of
the two coordinate pairs is switched once, controlled by the last
wire. The borrow computation uses the same clean tape as the rotation.
-/

namespace Fourier.Staircase.Switch
open CliffordT Rotation Reversible Boolean Boolean.Arithmetic

structure Rails (n r : ℕ) where
  left : Fin r ↪ Fin n
  right : Fin r ↪ Fin n
  apart : ∀ i j, left i ≠ right j

namespace Rails
variable {n r m : ℕ} (p : Rails n r)

def step (m : ℕ) (j : Fin r) : List (Reversible (n+m+1)) :=
  Routing.bitSwitch (Fin.last _) ((p.left j).castAdd m).castSucc
    ((p.right j).castAdd m).castSucc (Fin.castSucc_lt_last _).ne'
    (Fin.castSucc_lt_last _).ne' (by simpa using p.apart j j)

def swap (m : ℕ) := (List.finRange r).flatMap (p.step m)

theorem cost (m : ℕ) : bill (p.swap m) = 17*r := by
  have f (js : List (Fin r)) : bill (js.flatMap (p.step m)) = 17*js.length := by
    induction js with
    | nil => rfl
    | cons j js ih =>
      rw [List.flatMap_cons,bill_append,ih,List.length_cons,Nat.mul_succ,
        show bill (p.step m j) = 17 by rfl,Nat.add_comm]
  simpa [swap] using f (List.finRange r)

private theorem step_at (j : Fin r) (x : Bits (n+m+1)) (i : Fin (n+m+1)) :
    execute (p.step m j) x i = if x (Fin.last _) then
      x (Equiv.swap ((p.left j).castAdd m).castSucc ((p.right j).castAdd m).castSucc i)
    else x i := Routing.bitSwitch_eval _ _ _ _ _ _ x i

private theorem outside (js : List (Fin r)) (x : Bits (n+m+1)) (i : Fin (n+m+1))
    (off : ∀ j ∈ js, i ≠ ((p.left j).castAdd m).castSucc ∧
      i ≠ ((p.right j).castAdd m).castSucc) :
    execute (js.flatMap (p.step m)) x i = x i := by
  induction js generalizing x with
  | nil => rfl
  | cons j js ih =>
    obtain ⟨l,h⟩ := off j List.mem_cons_self
    rw [List.flatMap_cons,execute_append,ih _ (fun k hk => off k (List.mem_cons_of_mem _ hk)),
      step_at,Equiv.swap_apply_of_ne_of_ne l h,ite_self]

private theorem pair_at (js : List (Fin r)) (nd : js.Nodup) (x : Bits (n+m+1))
    (i : Fin r) (hi : i ∈ js) :
    let l := ((p.left i).castAdd m).castSucc
    let h := ((p.right i).castAdd m).castSucc
    let y := execute (js.flatMap (p.step m)) x
    y l = (if x (Fin.last _) then x h else x l) ∧
      y h = (if x (Fin.last _) then x l else x h) := by
  dsimp only
  induction js generalizing x with
  | nil => simp at hi
  | cons j js ih =>
    obtain ⟨miss,nd⟩ := List.nodup_cons.mp nd
    rw [List.flatMap_cons,execute_append]
    rcases List.mem_cons.mp hi with rfl | mem
    · rw [outside _ _ _ _ (by
        intro l hl
        simp [p.apart,show i ≠ l from fun e => miss (e.symm ▸ hl)]),
        outside _ _ _ _ (by
        intro l hl
        simp [Ne.symm (p.apart l i),show i ≠ l from fun e => miss (e.symm ▸ hl)])]
      simp only [step_at,Equiv.swap_apply_left,Equiv.swap_apply_right,and_self]
    · have ne : i ≠ j := by rintro rfl; contradiction
      have a : ((p.left i).castAdd m).castSucc ≠ ((p.left j).castAdd m).castSucc := by simp [ne]
      have b : ((p.left i).castAdd m).castSucc ≠ ((p.right j).castAdd m).castSucc := by
        simp [p.apart]
      have c : ((p.right i).castAdd m).castSucc ≠ ((p.left j).castAdd m).castSucc := by
        simp [Ne.symm (p.apart j i)]
      have d : ((p.right i).castAdd m).castSucc ≠ ((p.right j).castAdd m).castSucc := by simp [ne]
      have last := (Fin.castSucc_lt_last ((p.left j).castAdd m)).ne'
      have last' := (Fin.castSucc_lt_last ((p.right j).castAdd m)).ne'
      simpa only [step_at,Equiv.swap_apply_of_ne_of_ne a b,Equiv.swap_apply_of_ne_of_ne c d,
        Equiv.swap_apply_of_ne_of_ne last last',ite_self] using ih nd (execute (p.step m j) x) mem

structure Exchanged (x y : Bits n) : Prop where
  left : ∀ i, y (p.left i) = x (p.right i)
  right : ∀ i, y (p.right i) = x (p.left i)
  rest : ∀ i, (∀ j, i ≠ p.left j) → (∀ j, i ≠ p.right j) → y i = x i

theorem Exchanged.symm {p : Rails n r} {x y : Bits n} (h : p.Exchanged x y) : p.Exchanged y x :=
  ⟨fun i => (h.right i).symm,fun i => (h.left i).symm,fun i a b => (h.rest i a b).symm⟩

theorem execute_swap {x y : Bits n} (h : p.Exchanged x y) (b : Bits 1) (m : ℕ) :
    execute (p.swap m) (join (fresh m x) b) = join (fresh m (if b 0 then y else x)) b := by
  funext i
  cases i using Fin.lastCases with
  | last =>
    rw [swap,outside _ _ _ _ (fun _ _ =>
      ⟨(Fin.castSucc_lt_last _).ne',(Fin.castSucc_lt_last _).ne'⟩),join_last,join_last]
  | cast i =>
    cases i using Fin.addCases with
    | right i =>
      rw [swap,outside _ _ _ _ (by
        intro j _
        simp only [ne_eq,Fin.ext_iff,Fin.val_castSucc,Fin.val_natAdd,Fin.val_castAdd]
        omega),join_old,join_old]
      simp [fresh]
    | left i =>
      by_cases left : ∃ j, i = p.left j
      · obtain ⟨j,rfl⟩ := left
        rw [swap,(p.pair_at _ (List.nodup_finRange _) _ j (List.mem_finRange _)).1]
        cases hb : b 0 <;> simp [fresh,hb,h.left]
      by_cases right : ∃ j, i = p.right j
      · obtain ⟨j,rfl⟩ := right
        rw [swap,(p.pair_at _ (List.nodup_finRange _) _ j (List.mem_finRange _)).2]
        cases hb : b 0 <;> simp [fresh,hb,h.right]
      push Not at left right
      rw [swap,outside _ _ _ _ (by intro j _; simp [left,right])]
      cases b 0 <;> simp [fresh,h.rest i left right]

end Rails
end Fourier.Staircase.Switch
