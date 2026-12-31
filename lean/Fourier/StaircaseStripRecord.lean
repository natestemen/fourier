import Fourier.StaircaseStripSigns

/-!
# Fixed physical representation of a strip

The register contains the orientation, a zero, and two banks of
translated endpoints. Only the upper bank changes during emission.
The prefix is arbitrary, including previously emitted letters.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Peel
open CliffordT CliffordT.Boolean FiniteExterior Strip

namespace Stock

variable {a : Plan} {r : ℕ} (D : Stock a r)

def raise (d n : ℕ) := Digit.binary (d+1) (n+2^d)
def lower (j : Fin r) := raise a.d (D.lines.lo j)
def upper (j : Fin r) := raise a.d (D.lines.hi j)

theorem lower_lt (j : Fin r) : D.lines.lo j < 2^a.d := (D.lines.le j).trans_lt (D.fits.grid j)

theorem val {n d : ℕ} (h : n < 2^d) :
    Compare.value (raise d n) = n+2^d :=
  Digit.binary_value _ _ (by rw [pow_succ]; omega)

theorem fixed {E : Stock a r} (l : ∀ j, D.lower j = E.lower j) (h : ∀ j, D.upper j = E.upper j) :
    D = E := by
  have eq : D.lines.lo = E.lines.lo := by
    funext j
    have e := congrArg Compare.value (l j)
    rw [lower,lower,val (D.lower_lt j),val (E.lower_lt j)] at e
    exact Nat.add_right_cancel e
  have eh : D.lines.hi = E.lines.hi := by
    funext j
    have e := congrArg Compare.value (h j)
    rw [upper,upper,val (D.fits.grid j),val (E.fits.grid j)] at e
    exact Nat.add_right_cancel e
  rcases D with ⟨⟨_,_,_,_⟩,_,_⟩
  rcases E with ⟨⟨_,_,_,_⟩,_,_⟩
  dsimp only at eq eh
  subst_vars
  rfl

def drop (i : D.lines.Active) : Stock a r where
  lines := D.lines.drop i
  fits := {
    capacity := D.fits.capacity
    grid := by
      intro j
      apply lt_of_le_of_lt _ (D.fits.grid j)
      simp [Lines.drop,Function.update_apply]
      split
      · next h => subst j; omega
      · exact le_rfl }
  spare := D.spare

end Stock

namespace Record
variable {a : Plan} {r b : ℕ} (D : Stock a r) (p : Bits b) (s : Orientation)

abbrev side (r d : ℕ) := r*(d+1)
abbrev fixed (b r d : ℕ) := b+2+side r d
abbrev size (b r d : ℕ) := fixed b r d+side r d
def mode (s : Orientation) : Bits 2 := ![false,Sign.vertical s]
def base : Bits (fixed b r a.d) := Fin.append (Fin.append p (mode s)) (Bank.flatten D.lower)
def bits : Bits (size b r a.d) := Fin.append (base D p s) (Bank.flatten D.upper)

section
variable (b r d : ℕ)

def modeWire (j : Fin 2) : Fin (size b r d) :=
  ((Fin.natAdd b j).castAdd (side r d)).castAdd (side r d)

def lo (i : Fin r) (j : Fin (d+1)) : Fin (size b r d) :=
  (Fin.natAdd (b+2) (finProdFinEquiv (i,j))).castAdd (side r d)

def hi (i : Fin r) (j : Fin (d+1)) : Fin (size b r d) :=
  Fin.natAdd (fixed b r d) (finProdFinEquiv (i,j))

end

theorem at_mode (j : Fin 2) :
    bits D p s (modeWire b r a.d j) = mode s j := by
  rw [bits,modeWire,Fin.append_left,base,Fin.append_left,Fin.append_right]

theorem at_lo (i : Fin r) : bits D p s ∘ lo b r a.d i = D.lower i := by
  funext j
  rw [Function.comp_apply,bits,lo,Fin.append_left,base,Fin.append_right,Bank.flatten_at]

theorem at_hi (i : Fin r) : bits D p s ∘ hi b r a.d i = D.upper i := by
  funext j
  rw [Function.comp_apply,bits,hi,Fin.append_right,Bank.flatten_at]

def decode (a : Plan) (b r : ℕ) (x : Bits (size b r a.d)) : Option (Stock a r) :=
  if h : ∃ E : Stock a r, (∀ i, x ∘ lo b r a.d i = E.lower i) ∧
      ∀ i, x ∘ hi b r a.d i = E.upper i then some h.choose else none

theorem name : decode a b r (bits D p s) = some D := by
  have h : ∃ E : Stock a r, (∀ i, bits D p s ∘ lo b r a.d i = E.lower i) ∧
      ∀ i, bits D p s ∘ hi b r a.d i = E.upper i := ⟨D,at_lo D p s,at_hi D p s⟩
  rw [decode,dif_pos h]
  exact congrArg some (Stock.fixed _
    (fun i => (h.choose_spec.1 i).symm.trans (at_lo D p s i))
    (fun i => (h.choose_spec.2 i).symm.trans (at_hi D p s i)))

end Record
end Fourier.Staircase.Peel
