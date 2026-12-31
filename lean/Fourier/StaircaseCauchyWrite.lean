import Fourier.StaircaseCauchyRecords

/-!
# Writing one classical record into the clean gap

The fixed-record lists below are used to identify a section of a
single record-controlled circuit. The list of X gates will be replaced
by a CNOT from every record wire.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open CliffordT.Reversible
namespace Writer
variable {n r q : ℕ}

def xs (l : List (Fin q)) := l.map Reversible.x

theorem bit (l : List (Fin q)) (nd : l.Nodup) (x : Bits q) (i : Fin q) :
    execute (xs l) x i = if i ∈ l then !(x i) else x i := by
  induction l generalizing x with
  | nil => simp [xs]
  | cons j l ih =>
    obtain ⟨fresh,no⟩ := List.nodup_cons.mp nd
    rw [xs,List.map_cons,execute_cons,← xs,ih no]
    by_cases e : i = j
    · simp [update,e,fresh]
    · simp [update,e]

def selected (v : Bits r) := (List.finRange r).filter v

def literal (f : Fin r ↪ Fin q) (v : Bits r) : Circuit q :=
  lower (xs ((selected v).map f))

theorem length (f : Fin r ↪ Fin q) (v : Bits r) : (literal f v).length ≤ r := by
  have h : (selected v).length ≤ r := by simpa using List.length_filter_le v (List.finRange r)
  simpa [literal,lower_length,xs,List.map_map,Function.comp_def,price] using h

theorem literal_eval (f : Fin r ↪ Fin q) (v : Bits r) (x : Bits q) :
    eval (literal f v) (ket x) = ket (mask f x v) := by
  rw [literal,ket,eval_lower_basis]
  apply congrArg (EuclideanSpace.basisFun _ ℂ)
  funext j
  have nd : (selected v).Nodup := (List.nodup_finRange _).filter _
  rw [bit _ (List.Nodup.map f.injective nd)]
  by_cases h : ∃ i, f i = j
  · obtain ⟨i,rfl⟩ := h
    cases e : v i <;> simp [selected,f.injective.eq_iff,e,mask]
  · have off : j ∉ (selected v).map f := fun eq =>
      h (by obtain ⟨i,_,e⟩ := List.mem_map.mp eq; exact ⟨i,e⟩)
    rw [if_neg off,mask,fill_outside _ _ _ _ h]

def tail (n r : ℕ) : Fin r ↪ Fin (n+r) := ⟨Fin.natAdd n,Fin.natAdd_injective _ _⟩

theorem literal_clean (fit : n+r ≤ q) (x : Bits n) (v : Bits r) :
    eval (literal ((tail n r).trans (Source.wires fit)) v)
      (ket (Source.pad ((Nat.le_add_right _ _).trans fit) x)) =
      ket (Source.pad fit (Fin.append x v)) := by
  rw [literal_eval]
  apply congrArg ket
  funext i
  let f := (tail n r).trans (Source.wires fit)
  let h := (Nat.le_add_right _ _).trans fit
  by_cases e : ∃ j, f j = i
  · obtain ⟨j,rfl⟩ := e
    rw [mask,fill_apply,Source.pad_outside h _ _ (by simp [tail,Source.wires])]
    change (false ^^ v j) = Source.pad fit _ (Source.wires fit (Fin.natAdd n j))
    rw [Source.pad_wire,Fin.append_right,Bool.false_xor]
  · rw [mask,fill_outside _ _ _ _ e]
    by_cases lo : i.val < n+r
    · obtain ⟨j,near⟩ : ∃ j, i = Source.wires fit j := ⟨⟨_,lo⟩,Fin.ext rfl⟩
      rw [near,Source.pad_wire]
      cases j using Fin.addCases with
      | left p => exact (Source.pad_wire h x p).trans (Fin.append_left x v p).symm
      | right p => exact (e ⟨p,near.symm⟩).elim
    · rw [Source.pad_outside h _ _ (by omega),Source.pad_outside fit _ _ (by omega)]

end Writer
end Fourier.Staircase.Cauchy
