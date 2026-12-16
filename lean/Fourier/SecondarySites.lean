import Fourier.SecondaryProgram
import Fourier.SecondaryReseed

/-!
# Physical carrier intervals on every intermediate list

The carrier of a named band acts on its current contiguous block,
even after the band has moved away from its parent chunk. The
embedding is trivial for names outside the list. Disjointness and
transport are proved pointwise on physical positions.
-/

noncomputable section
open scoped Classical
namespace Fourier.Secondary
open Young Benes Equiv Contents.Reading.Bank Carrier.Circuit

def start (w : Slot → ℕ) (x : Slot) : ℕ → List Slot → ℕ
  | a,[] => a
  | a,y :: ys => if x = y then a else start w x (a+w y) ys

variable {N a : ℕ} {w : Slot → ℕ} {x y : Slot} {xs ys : List Slot} {ms : List Move}

theorem start_loc (hx : x ∈ xs) (w : Slot → ℕ) (a k : ℕ) :
    Loc w x k a xs (start w x a xs + k) := by
  induction xs generalizing a with
  | nil => contradiction
  | cons y ys ih =>
    rw [start,Loc]
    split
    next eq => exact .inl ⟨eq,rfl⟩
    next ne => exact .inr (ih ((List.mem_cons.mp hx).resolve_left ne) _)

theorem start_fit (hx : x ∈ xs) (fit : a + width w xs ≤ N) : start w x a xs + w x ≤ N := by
  induction xs generalizing a with
  | nil => contradiction
  | cons y ys ih =>
    rw [width_cons] at fit
    rw [start]
    split
    next eq => rw [eq];omega
    next ne => exact ih ((List.mem_cons.mp hx).resolve_left ne) (by omega)

theorem Loc.slot_eq {k l i : ℕ} (hk : k < w x) (hl : l < w y)
    (u : Loc w x k a xs i) (v : Loc w y l a xs i) : x = y := by
  induction xs generalizing a with
  | nil => contradiction
  | cons z zs ih =>
    rw [Loc] at u v
    rcases u with ⟨rfl,e⟩|u <;> rcases v with ⟨rfl,f⟩|v
    · rfl
    · have := v.bounds hl;omega
    · have := u.bounds hk;omega
    · exact ih u v

def embed (N a : ℕ) (w : Slot → ℕ) (xs : List Slot) (x : Slot) : GroupN (w x) →* GroupN N :=
  if hx : x ∈ xs ∧ start w x a xs + w x ≤ N then Benes.put _ hx.2 else 1

theorem embed_mem (hx : x ∈ xs) (fit : a + width w xs ≤ N) :
    embed N a w xs x = Benes.put (start w x a xs) (start_fit hx fit) := by
  rw [embed,dif_pos ⟨hx,start_fit hx fit⟩]

theorem embed_step (fit : a + width w xs ≤ N) (g : GroupN (w x)) (i : Fin N) :
    embed N a w xs x g i = i ∨
      (∃ k, k < w x ∧ Loc w x k a xs i.val) ∧
      ∃ k, k < w x ∧ Loc w x k a xs (embed N a w xs x g i).val := by
  by_cases mem : x ∈ xs
  · rw [embed_mem mem fit]
    by_cases out : i.val < start w x a xs ∨ start w x a xs + w x ≤ i.val
    · exact Or.inl (put_outside _ _ _ out)
    right
    let k : Fin (w x) := ⟨i.val-start w x a xs,by omega⟩
    have eq : i.val = start w x a xs + k.val := by dsimp [k];omega
    rw [put_inside _ g i k eq]
    exact ⟨⟨k,k.isLt,eq.symm ▸ start_loc mem w a k⟩,
      ⟨g k,(g k).isLt,start_loc mem w a _⟩⟩
  · rw [embed,dif_neg (fun e => mem e.1)]
    exact Or.inl rfl

theorem embed_fixes (fit : a + width w xs ≤ N) (ne : x ≠ y) (g : GroupN (w x))
    (i : Fin N) {l : ℕ} (hl : l < w y) (v : Loc w y l a xs i.val) :
    embed N a w xs x g i = i := by
  rcases embed_step fit g i with e|⟨⟨k,hk,u⟩,_⟩
  · exact e
  · exact (ne (u.slot_eq hk hl v)).elim

theorem embed_commute (fit : a + width w xs ≤ N) (ne : x ≠ y)
    (g : GroupN (w x)) (h : GroupN (w y)) :
    Commute (embed N a w xs x g) (embed N a w xs y h) := by
  apply Equiv.ext
  intro i
  rw [Perm.mul_apply,Perm.mul_apply]
  rcases embed_step fit g i with e|⟨⟨k,hk,u⟩,⟨l,hl,v⟩⟩
  · rw [e]
    rcases embed_step fit h i with f|⟨_,⟨l,hl,v⟩⟩
    · rw [f,e]
    · exact embed_fixes fit ne _ _ hl v
  · rw [embed_fixes fit ne.symm h i hk u,embed_fixes fit ne.symm h _ hl v]

variable {X : Type}

def carriers (D : Action N X) (a : ℕ) (w : Slot → ℕ) (xs : List Slot) : Family w X :=
  fun x g => D (embed N a w xs x g)

theorem carriers_law {D : Action N X} (law : Law D) (a : ℕ) (w : Slot → ℕ)
    (xs : List Slot) (x : Slot) : Law (carriers D a w xs x) := law.restrict _

theorem independent {D : Action N X} (law : Law D) (fit : a + width w xs ≤ N) :
    Independent (carriers D a w xs) := by
  intro x y ne g h v
  unfold carriers
  rw [law.mul,law.mul,(embed_commute fit ne g h).eq]

end Fourier.Secondary
