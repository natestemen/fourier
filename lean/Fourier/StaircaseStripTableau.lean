import Fourier.StaircaseStripUniform
import Fourier.StaircaseStripDiagram
import Fourier.StripUniqueness

/-!
# The signed Young column, including illegal words and padding

The output word contains actual signed contents of a suffix tableau,
in tableau order. Illegal permutations disappear in the equality of
vectors. In particular their arbitrary encodings cannot affect the
implemented column.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Peel.Diagram
open CliffordT CliffordT.Synthesis FiniteExterior Equiv Strip Triangular Contents Young Young.StripSeed

variable {m n h b r k l : ℕ} {s : Orientation} {κ : Shape m} {ν : Shape n}

def suffix (s : Orientation) (len : n = m+k) (o : ℕ) (U : Tableau ν) (j : Fin k) :=
  (code s (U.box ((band m n k len.ge).slot j)) + (o:ℤ)).toNat

variable (v : Valid s κ.val ν.val) (len : n = m+k) (T : Tableau κ) (o : ℕ)

theorem sum_extensions {E : Type} [AddCommMonoid E] [Module ℂ E] (F : (Fin k → ℕ) → E) :
    (∑ τ : Perm (Fin k), (s.coeff (v.labels (length_eq κ ν len)) τ : ℂ) •
      F (shifted v (length_eq κ ν len) o ∘ τ)) =
    ∑ U : Tableau ν, (StripSeed.vector v len T U : ℂ) • F (suffix s len o U) := by
  let e := orderEquiv v len T
  let q := v.labels (length_eq κ ν len)
  let Y := {τ : Perm (Fin k) // Legal (q ∘ τ)}
  let G (τ : Y) := (s.coeff q τ.val : ℂ) • F (shifted v (length_eq κ ν len) o ∘ τ.val)
  trans ∑ τ : Y, G τ
  · symm
    refine Fintype.sum_of_injective Subtype.val Subtype.val_injective _ _ ?_ (fun _ => rfl)
    intro τ bad
    have no : ¬ Legal (q ∘ τ) := fun h => bad ⟨⟨τ,h⟩,rfl⟩
    have empty := root_zero _ ((v.separated _).permute q τ) no
    have zero : ∀ w : Orientation, w.coeff q τ = 0 := by
      intro w
      cases w <;> simp [Orientation.coeff,V,H,empty]
    change (s.coeff q τ : ℂ) • _ = _
    rw [zero,Complex.ofReal_zero,zero_smul]
  · refine Fintype.sum_of_injective (fun τ : Y => (e τ).val)
      (Subtype.val_injective.comp e.injective) _ _ ?_ ?_
    · intro U out
      have z : StripSeed.vector v len T U = 0 := by
        by_contra nz
        have h := vector_prefix v len T U nz
        obtain ⟨τ,eq⟩ := e.surjective ⟨U,h⟩
        exact out ⟨τ,congrArg Subtype.val eq⟩
      simp [z]
    · intro τ
      have a : suffix s len o (e τ).val = shifted v (length_eq κ ν len) o ∘ τ.val := by
        funext j
        simp only [suffix,shifted,Function.comp_apply]
        rw [show (e τ).val = ordered v len T τ.val τ.property by rfl,ordered_box]
      have b : StripSeed.vector v len T (e τ).val = s.coeff q τ.val :=
        ordered_coeff v len T τ.val τ.property
      rw [a,b]

variable {a : Plan} (D : Stock a r) (p : Bits b) (w : Tape.words h a.d) (f : Fin k ↪ Fin h)

def expanded : State (Tape.wires a b r h) :=
  ∑ U : Tableau ν, (StripSeed.vector v len T U : ℂ) •
    Tape.frame D.exhausted p s (Tape.write f w (suffix s len o U))

theorem convert (offset : ν.val.card ≤ o) :
    Tape.vector D p s w f o (shifted v (length_eq κ ν len) o) =
      expanded v len T o D p w f := by
  rw [Tape.vector,labels _ _ _ offset]
  exact sum_extensions v len T o (fun z => Tape.frame D.exhausted p s (Tape.write f w z))

theorem tableau (offset : ν.val.card ≤ o) (spare : r < a.K)
    (fits : o+ν.val.card+r < 2^a.d) (room : count s ν.val ≤ r)
    (g : Fin l ↪ Fin h) (le : k ≤ l) (free : ∀ j, w (g j) = fun _ => false)
    (K : Routine) :
    let C := stock v o offset a spare fits.le
    Tape.ideal a b r spare.le g (Tape.frame C p s w) =
      expanded v len T o C p w (Tape.take g le) := by
  let C := stock v o offset a spare fits.le
  have safe : C.Safe := by
    intro j
    have bound : C.lines.hi j < o+ν.val.card+r := grid v o offset j
    exact (Nat.succ_le_of_lt ((C.lines.le j).trans_lt bound)).trans_lt fits
  have e : C.lines.Lists (shifted v (length_eq κ ν len) o) :=
    lists v _ o offset room
  exact (Tape.uniform C p s w spare.le safe K o g le e free).trans
    (convert v len T o C p w _ offset)

end Fourier.Staircase.Peel.Diagram
