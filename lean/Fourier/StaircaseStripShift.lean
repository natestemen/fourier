import Fourier.StaircaseStripAdjust
import Fourier.StaircaseStripRecord

/-!
# The two comparison passes agree on the mutable endpoint bank

The matching upper endpoint is unique both before and after the
change. Strict separation persists even when a line reaches length
zero. The whole register update is an exact Clifford+T word.
-/

noncomputable section
namespace Fourier.Staircase.Peel.Shift
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Compare
open Strip FiniteExterior

variable (m b r d : ℕ)
abbrev width := Record.size b r d + m + (d+1)
def old (j : Fin (Record.size b r d)) : Fin (width m b r d) := (j.castAdd m).castAdd (d+1)

def target : Fin (r*(d+1)) ↪ Fin (width m b r d) where
  toFun i := old m b r d (Fin.natAdd (Record.fixed b r d) i)
  inj' i j eq := Fin.ext (by simpa [old] using congrArg Fin.val eq)

def bus : Sign.Bus (width m b r d) r d where
  z := old m b r d (Record.modeWire b r d 0)
  s := old m b r d (Record.modeWire b r d 1)
  lo i := old m b r d (Record.lo b r d i 0)
  hi i := old m b r d ∘ Record.hi b r d i
  next := Fin.natAdd (Record.size b r d + m)

variable {b r d} {a : Plan} (D : Stock a r) (p : Bits b) (s : Orientation)
    (v : Bits (a.d+1)) (i : D.lines.Active)

def state : Bits (width m b r a.d) :=
  Fin.append (Fin.append (Record.bits D p s) (fun _ : Fin m => false)) v

theorem previous (j : Fin (Record.size b r a.d)) :
    state m D p s v (old m b r a.d j) = Record.bits D p s j := by
  rw [state,old,Fin.append_left,Fin.append_left]

theorem read_hi (j : Fin r) :
    state m D p s v ∘ (bus m b r a.d).hi j = D.upper j :=
  (funext fun l => previous m D p s v (Record.hi b r a.d j l)).trans (Record.at_hi D p s j)

theorem read_bank (j : Fin (r*(a.d+1))) :
    state m D p s v (target m b r a.d j) = Bank.flatten D.upper j := by
  rw [target,Function.Embedding.coeFn_mk,previous,Record.bits,Fin.append_right]

theorem same :
    SameOutside (target m b r a.d) (state m D p s v) (state m (D.drop i) p s v) := by
  intro j h
  cases j using Fin.addCases with
  | right j => simp only [state,Fin.append_right]
  | left j =>
    cases j using Fin.addCases with
    | right j => simp only [state,Fin.append_left,Fin.append_right]
    | left j =>
      cases j using Fin.addCases with
      | left j =>
        simp only [state,Fin.append_left,Record.bits]
        rfl
      | right j => exact (h ⟨j,rfl⟩).elim

def coord := D.lines.hi i.val+2^a.d

theorem valid (t : ℕ) (e : value v = t) (pos : 0 < t) (after : Bool) (j : Fin r)
    (hit : D.lines.hi j + 2^a.d = if after then t-1 else t) :
    Adjust.Ready (bus m b r a.d) after (state m D p s v) j t := by
  refine ⟨(previous m D p s v _).trans (Record.at_mode D p s 0),?_,pos,?_⟩
  · have q : state m D p s v ∘ (bus m b r a.d).next = v := funext fun l =>
      Fin.append_right (Fin.append (Record.bits D p s) (fun _ : Fin m => false)) v l
    rw [q,e]
  · intro l
    rw [read_hi,Stock.upper,Stock.val (D.fits.grid l),← hit,Nat.add_left_inj,
      D.lines.mono.injective.eq_iff]

theorem hit :
    (D.drop i).lines.hi i.val+2^a.d = coord D i-1 := by
  simp only [Stock.drop,Lines.drop,Function.update_self,coord]
  exact (Nat.sub_add_comm (show 1 ≤ D.lines.hi i.val from Nat.zero_lt_of_lt i.property)).symm

theorem xor (j : Fin (r*(a.d+1))) :
    (state m D p s v (target m b r a.d j) ^^
      Bank.flatten (Adjust.delta (d := a.d) i.val (coord D i)) j) =
      state m (D.drop i) p s v (target m b r a.d j) := by
  obtain ⟨⟨l,t⟩,rfl⟩ := finProdFinEquiv.surjective j
  rw [read_bank,read_bank,Bank.flatten_at,Bank.flatten_at,Bank.flatten_at,Adjust.delta]
  by_cases e : l = i.val
  · subst l
    rw [if_pos rfl,Stock.upper,Stock.upper,Stock.raise,Stock.raise,hit]
    simp [coord]
  · simp [e,Stock.upper,Stock.drop,Lines.drop]

variable {u : ℕ}
section
variable (b r d : ℕ)
def room (r d u : ℕ) := Delta.size (d+1)+r*(d+1) ≤ u

def circuit (h : room r d u) : Circuit (width m b r d+u+1) :=
  Mutation.circuit (target m b r d) (Adjust.gather (bus m b r d) false)
    (Adjust.gather (bus m b r d) true) (by rw [Nat.add_assoc]; exact (Nat.add_le_add_left h _).trans (Nat.le_succ _))

theorem count (h : room r d u) : (circuit m b r d h).length ≤
    4*(r*(30*Delta.size (d+1)+(d+1)))+r*(d+1) := by
  rw [circuit,Mutation.count]
  have := Adjust.price (bus m b r d) true
  have := Adjust.price (bus m b r d) false
  omega

end
theorem apply (h : room r a.d u) :
    eval (circuit m b r a.d h) (Digit.ket u (state m D p s (D.upper i.val)) false) =
      Digit.ket u (state m (D.drop i) p s (D.upper i.val)) false := by
  have e : value (D.upper i.val) = coord D i := Stock.val (D.fits.grid _)
  have pos : 0 < coord D i := by unfold coord; positivity
  refine Mutation.apply _ _ _ _ (same m D p s _ i) (xor m D p s _ i) _ _ _ ?_ ?_
  · exact Adjust.action _ (valid m D p s _ _ e pos false i.val rfl)
  · exact Adjust.action _ (valid m (D.drop i) p s _ _ e pos true i.val (hit D i))

end Fourier.Staircase.Peel.Shift
