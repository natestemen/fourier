import Fourier.SecondarySchedule

/-!
# Coordinates inside a weighted list of slots

A slot can have zero width. A location names a slot and its local
index, using an arbitrary ambient start. Swapping two adjacent slots
will transport these local coordinates without touching the others.
-/

namespace Fourier.Secondary

variable (w : Slot → ℕ)

def width (xs : List Slot) := (xs.map w).sum

@[simp] theorem width_nil : width w [] = 0 := rfl
@[simp] theorem width_cons (x : Slot) (xs : List Slot) :
    width w (x :: xs) = w x + width w xs := by simp [width]
@[simp] theorem width_append (xs ys : List Slot) :
    width w (xs ++ ys) = width w xs + width w ys := by simp [width]

theorem width_perm {xs ys : List Slot} (h : xs.Perm ys) : width w xs = width w ys :=
  (h.map w).sum_eq

def Loc (x : Slot) (k : ℕ) : ℕ → List Slot → ℕ → Prop
  | _,[],_ => False
  | a,y :: ys,i => (x = y ∧ i = a+k) ∨ Loc x k (a+w y) ys i

variable {w} {x : Slot} {k a i j : ℕ} {xs ys : List Slot}

theorem loc_append :
    Loc w x k a (xs ++ ys) i ↔ Loc w x k a xs i ∨ Loc w x k (a+width w xs) ys i := by
  induction xs generalizing a with
  | nil => simp [Loc]
  | cons y xs ih => simp only [List.cons_append,Loc,ih,width_cons,Nat.add_assoc,or_assoc]

theorem Loc.mem (h : Loc w x k a xs i) : x ∈ xs := by
  induction xs generalizing a with
  | nil => contradiction
  | cons y ys ih =>
    rw [Loc] at h
    exact List.mem_cons.mpr (h.imp And.left (ih (a := a+w y)))

theorem Loc.bounds (h : Loc w x k a xs i) (inside : k < w x) :
    a ≤ i ∧ i < a + width w xs := by
  induction xs generalizing a with
  | nil => contradiction
  | cons y ys ih =>
    rw [Loc] at h
    rw [width_cons]
    rcases h with ⟨rfl,rfl⟩|h
    · omega
    · have := ih h
      omega

theorem Loc.unique (h : Loc w x k a xs i) (g : Loc w x k a xs j) (nd : xs.Nodup) :
    i = j := by
  induction xs generalizing a with
  | nil => contradiction
  | cons y ys ih =>
    rw [Loc] at h g
    obtain ⟨absent,nd⟩ := List.nodup_cons.mp nd
    rcases h with ⟨rfl,rfl⟩|h <;> rcases g with ⟨e,e'⟩|g
    · exact e'.symm
    · exact (absent g.mem).elim
    · subst y; exact (absent h.mem).elim
    · exact ih h g nd

theorem locate (lo : a ≤ i) (hi : i < a + width w xs) :
    ∃ x k, k < w x ∧ Loc w x k a xs i := by
  induction xs generalizing a with
  | nil => rw [width_nil] at hi;omega
  | cons y ys ih =>
    rw [width_cons] at hi
    by_cases h : i < a + w y
    · exact ⟨y,i-a,by omega,by rw [Loc]; exact Or.inl ⟨rfl,by omega⟩⟩
    · obtain ⟨x,k,hk,loc⟩ := ih (a := a+w y) (by omega) (by omega)
      exact ⟨x,k,hk,by rw [Loc]; exact Or.inr loc⟩

theorem row_slots {d : Bool} {c : ℕ} {ks : List ℕ} (h : x ∈ row d c ks) :
    x.side = d ∧ x.chunk = c ∧ x.band ∈ ks := by
  obtain ⟨b,hb,rfl⟩ := List.mem_map.mp h
  exact ⟨rfl,rfl,hb⟩

theorem row_nodup (d : Bool) (c : ℕ) {ks : List ℕ} (h : ks.Nodup) : (row d c ks).Nodup :=
  h.map (fun _ _ e => (Slot.mk.inj e).2.2)

theorem rows_slots {d : Bool} {cs ks : List ℕ} (h : x ∈ rows d cs ks) :
    x.side = d ∧ x.chunk ∈ cs ∧ x.band ∈ ks := by
  obtain ⟨c,hc,h⟩ := List.mem_flatMap.mp h
  obtain ⟨d',e,hb⟩ := row_slots h
  exact ⟨d',e.symm ▸ hc,hb⟩

theorem rows_nodup (d : Bool) {cs ks : List ℕ} (hc : cs.Nodup) (hk : ks.Nodup) :
    (rows d cs ks).Nodup := by
  induction cs with
  | nil => exact .nil
  | cons c cs ih =>
    obtain ⟨absent,nodup⟩ := List.nodup_cons.mp hc
    change (row d c ks ++ rows d cs ks).Nodup
    refine List.nodup_append.mpr ⟨row_nodup d c hk,ih nodup,?_⟩
    intro x hx y hy e
    subst y
    exact absent ((row_slots hx).2.1 ▸ (rows_slots hy).2.1)

theorem unique (d : Bool) (s j : ℕ) : (initial d s j).Nodup := by
  have nd (e : Bool) : (slots e s j).Nodup := rows_nodup _ List.nodup_range List.nodup_range
  refine List.nodup_append.mpr ⟨nd _,nd _,?_⟩
  intro x hx y hy e
  subst y
  have contra := (rows_slots hx).1.symm.trans (rows_slots hy).1
  cases d <;> contradiction

end Fourier.Secondary
