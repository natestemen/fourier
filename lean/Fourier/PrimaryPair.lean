import Fourier.PrimaryEncounter

/-!
# Stable exchange of two lists of signed pieces

The lists contain all padded zero entries. The physical intervals
are obtained by prefix sums. For a vertical first list the code
takes the adjoint order of the horizontal-first exchange.
-/

noncomputable section
namespace Fourier.Primary
open Young Young.Cut.Panel Secondary Contents Carrier.Circuit Strip

variable {X : Type} {N a b : ℕ} {D : Action N X} {σ : Orientation} {z : X → ℂ}
  {xs : List ℕ}

theorem Chain.element (h : Chain D σ z a xs b) {k : ℕ} (hk : k < xs.length) :
    SignedAt D (a + (xs.take k).sum) xs[k] σ z := by
  induction h generalizing k with
  | nil => simp at hk
  | @cons a n xs b f h ih =>
    cases k with
    | zero => simpa using f
    | succ k =>
      simp only [List.take_succ_cons,List.sum_cons,List.getElem_cons_succ,← Nat.add_assoc]
      exact ih (by simpa using hk)

structure Pair where
  entries : Bool → List ℕ
  sign : Bool → Orientation

namespace Pair

variable (p : Pair)

def weight (x : Slot) := ((p.entries x.side)[x.band]?).getD 0
def names (d : Bool) := row d 0 (List.range (p.entries d).length)
def input := p.names false ++ p.names true
def output := p.names true ++ p.names false

def ribbons :=
  match p.sign false with
  | .horizontal => cross (p.names false) (p.names true)
  | .vertical => (cross (p.names true) (p.names false)).reverse.map Move.flip

theorem ribbons_trace : Trace p.input p.ribbons p.output := by
  unfold ribbons
  split
  · exact cross_trace _ _
  · exact (cross_trace _ _).back

theorem ribbons_pair {m : Move} (hm : m ∈ p.ribbons) :
    m.x ∈ p.names false ∧ m.y ∈ p.names true := by
  unfold ribbons at hm
  split at hm
  · exact cross_mem hm
  · obtain ⟨n,hn,rfl⟩ := List.mem_map.mp hm
    exact (cross_mem (List.mem_reverse.mp hn)).symm

theorem ribbons_count :
    p.ribbons.length = (p.entries false).length * (p.entries true).length := by
  unfold ribbons
  split <;> simp [cross_count,names,Nat.mul_comm]

theorem unique (d : Bool) : (p.names d ++ p.names (!d)).Nodup := by
  refine List.nodup_append.mpr ⟨row_nodup _ _ List.nodup_range,row_nodup _ _ List.nodup_range,?_⟩
  intro x hx y hy e
  subst y
  have eq := (row_slots hx).1.symm.trans (row_slots hy).1
  cases d <;> contradiction

theorem weight_eq (d : Bool) {k : ℕ} (lt : k < (p.entries d).length) :
    p.weight ⟨d,0,k⟩ = (p.entries d)[k] := by
  simp [weight,List.getElem?_eq_getElem lt]

theorem partial_width (d : Bool) {k : ℕ} (le : k ≤ (p.entries d).length) :
    width p.weight (row d 0 (List.range k)) = ((p.entries d).take k).sum := by
  induction k with
  | zero => simp [row]
  | succ k ih =>
    rw [List.range_succ,show row d 0 (List.range k ++ [k]) =
      row d 0 (List.range k) ++ [⟨d,0,k⟩] by simp [row],width_append,ih (by omega),
      width_cons,width_nil,Nat.add_zero,weight_eq p d le,List.take_succ_eq_append_getElem le,
      List.sum_append,List.sum_singleton]

theorem total (d : Bool) : width p.weight (p.names d) = (p.entries d).sum := by
  rw [names,partial_width p d le_rfl,List.take_length]

def Fits (N a : ℕ) := a + width p.weight p.input ≤ N

def program (N a : ℕ) := Secondary.run N p.weight a p.ribbons

theorem program_perm (fit : p.Fits N a) :
    (p.program N a).perm =
      Benes.put a (show a + (width p.weight (p.names false) + width p.weight (p.names true)) ≤ N by
        rw [← width_append];exact fit)
        (Young.Cut.exchange (width p.weight (p.names false)) (width p.weight (p.names true))) :=
  p.ribbons_trace.exchange (p.unique true) _

theorem primitives (fit : p.Fits N a) :
    (p.program N a).primitives = (p.entries false).length * (p.entries true).length :=
  (p.ribbons_trace.valid fit).2.2.2.2.trans p.ribbons_count

def origin (a : ℕ) (d : Bool) := a + if d then (p.entries false).sum else 0

theorem at_run (a : ℕ) {d : Bool} {x : Slot} (hx : x ∈ p.names d) :
    start p.weight x a p.input = p.origin a d + ((p.entries d).take x.band).sum := by
  obtain ⟨k,hk,rfl⟩ := List.mem_map.mp hx
  have h := List.mem_range.mp hk
  apply start_eq _ (p.unique false)
  have loc := Chunks.row_loc p.weight (p.origin a d) ((d,0) : Chunks.Key 1) h
  erw [partial_width _ _ h.le] at loc
  rw [loc_append]
  cases d
  · exact .inl loc
  · rw [total];exact .inr loc

def Signed (D : Action N X) (a : ℕ) (z : X → ℂ) :=
  ∀ d, Chain D (p.sign d) z (p.origin a d) (p.entries d) (p.origin a d + (p.entries d).sum)

theorem entry_signed (sig : p.Signed D a z) {x : Slot} (mem : x ∈ p.input) :
    SignedAt D (start p.weight x a p.input) (p.weight x) (p.sign x.side) z := by
  have single (d : Bool) (h : x ∈ p.names d) :
      SignedAt D (start p.weight x a p.input) (p.weight x) (p.sign x.side) z := by
    rw [p.at_run a h]
    obtain ⟨k,hk,rfl⟩ := List.mem_map.mp h
    rw [p.weight_eq d (List.mem_range.mp hk)]
    exact (sig d).element (List.mem_range.mp hk)
  exact (List.mem_append.mp mem).elim (single _) (single _)

end Pair
end Fourier.Primary
